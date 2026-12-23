from __future__ import annotations

import gc
import json
import pickle
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from finrag.config import INDEX_DIR, QUESTION_RULES, TOP_K_RERANK, TOP_K_RETRIEVE
from finrag.embeddings import chroma_client, embed_texts, embeddings_available, rerank_pairs, reranker_available
from finrag.parse import Chunk

TOKEN_RE = re.compile(r"[A-Za-z0-9$%.\-]+")
NUMBER_RE = re.compile(r"\d")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


QUERY_EXPANSIONS = {
    "capital expenditure": "purchases of property plant and equipment PP&E cash flow investing capital spending",
    "capital expenditures": "purchases of property plant and equipment PP&E cash flow investing capital spending",
    "capex": "purchases of property plant and equipment PP&E cash flow investing capital spending",
    "ppne": "property plant and equipment net balance sheet",
    "pp&e": "property plant and equipment net",
    "net sales": "total net sales revenue",
    "revenue": "total revenue income statement year ended",
    "net income": "net income income statement year ended",
    "operating income": "operating income income statement year ended",
    "research and development": "research and development operating expenses",
    "cash": "cash and cash equivalents balance sheet current assets June 30",
    "operating margin": "operating income margin MD&A",
    "services margin": "services gross margin percentage",
    "organic": "organic sales change by business segment consumer",
    "dividend": "dividends per share consecutive years dividend increases",
    "quick ratio": "current assets inventories cash accounts receivable current liabilities",
}


def expand_query(query: str) -> str:
    if not QUESTION_RULES:
        return query
    lowered = query.lower()
    extras = [expansion for key, expansion in QUERY_EXPANSIONS.items() if key in lowered]
    if extras:
        return query + " " + " ".join(extras)
    return query


@dataclass
class Hit:
    chunk: dict
    score: float
    keyword_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None

    def citation(self) -> str:
        page = f"p.{self.chunk['page']}" if self.chunk.get("page") else "page n/a"
        year = self.chunk.get("fiscal_year") or (self.chunk.get("report_date") or "")[:4]
        return (
            f"{self.chunk['ticker']} {self.chunk['form']} FY{year} "
            f"{self.chunk.get('section') or 'Filing'} {page}"
        )


class HybridIndex:
    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.dense: np.ndarray | None = None
        self.chroma = None
        self.index_name = "default"
        self.mode = "finrag"

    def build(self, chunks: list[Chunk] | list[dict], mode: str = "finrag", name: str | None = None) -> None:
        if name:
            self.index_name = name
        self.mode = mode
        self.chunks = [chunk.to_dict() if isinstance(chunk, Chunk) else chunk for chunk in chunks]
        corpus = [self._search_text(chunk) for chunk in self.chunks]
        tokenized = [tokenize(text) or ["empty"] for text in corpus]
        self.bm25 = BM25Okapi(tokenized)
        del tokenized
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=50000,
        )
        tfidf = self.vectorizer.fit_transform(corpus)
        del corpus
        n_components = min(128, max(2, tfidf.shape[0] - 1), tfidf.shape[1] - 1)
        if n_components >= 2:
            self.svd = TruncatedSVD(n_components=n_components, random_state=13)
            dense = self.svd.fit_transform(tfidf)
            self.dense = normalize(dense)
        else:
            self.svd = None
            self.dense = normalize(tfidf.toarray())
        del tfidf
        gc.collect()
        self._build_embeddings()

    def save(self, name: str = "default") -> None:
        self.index_name = name
        path = INDEX_DIR / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(json.dumps(self.chunks))
        if self.chroma is None:
            self._build_embeddings()
        with (path / "index.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "vectorizer": self.vectorizer,
                    "svd": self.svd,
                    "dense": self.dense,
                    "mode": self.mode,
                },
                handle,
            )

    def load(self, name: str = "default") -> bool:
        path = INDEX_DIR / name
        chunks_path = path / "chunks.json"
        index_path = path / "index.pkl"
        if not chunks_path.exists() or not index_path.exists():
            return False
        self.chunks = json.loads(chunks_path.read_text())
        with index_path.open("rb") as handle:
            payload = pickle.load(handle)
        self.bm25 = payload["bm25"]
        self.vectorizer = payload["vectorizer"]
        self.svd = payload["svd"]
        self.dense = payload["dense"]
        self.mode = payload.get("mode", "finrag")
        self.index_name = name
        self._load_embeddings()
        return True

    def indexed_tickers(self) -> list[str]:
        return sorted({chunk["ticker"] for chunk in self.chunks})

    def _latest_10k_year(self, ticker: str | None) -> int | None:
        years = [
            int(chunk["fiscal_year"])
            for chunk in self.chunks
            if chunk.get("form") == "10-K"
            and chunk.get("fiscal_year")
            and (ticker is None or chunk.get("ticker") == str(ticker).upper())
        ]
        return max(years) if years else None

    def search(
        self,
        query: str,
        ticker: str | None = None,
        strategy: str = "hybrid_rerank",
        top_k: int = TOP_K_RERANK,
    ) -> list[Hit]:
        if not self.chunks or self.bm25 is None or self.vectorizer is None or self.dense is None:
            return []
        query = expand_query(query)
        years = {int(year) for year in re.findall(r"20\d{2}", query)}
        wants_latest = "latest" in query.lower()
        latest_year = self._latest_10k_year(ticker) if wants_latest else None
        if wants_latest and latest_year and not years:
            years = {latest_year}
        candidate_ids = [
            i
            for i, chunk in enumerate(self.chunks)
            if (ticker is None or chunk["ticker"] == ticker.upper())
            and (not years or chunk.get("fiscal_year") in years or any(str(year) in (chunk.get("text") or "") for year in years))
        ]
        if not candidate_ids:
            candidate_ids = [
                i for i, chunk in enumerate(self.chunks) if ticker is None or chunk["ticker"] == ticker.upper()
            ]
        if not candidate_ids:
            candidate_ids = list(range(len(self.chunks)))

        keyword_scores = self.bm25.get_scores(tokenize(query) or ["empty"])
        dense_scores = self._dense_scores(query)

        keyword_ranked = sorted(candidate_ids, key=lambda i: keyword_scores[i], reverse=True)[:TOP_K_RETRIEVE]
        dense_ranked = sorted(candidate_ids, key=lambda i: dense_scores[i], reverse=True)[:TOP_K_RETRIEVE]

        if strategy == "keyword":
            fused = keyword_ranked[:top_k]
            hits = [
                Hit(chunk=self.chunks[i], score=float(keyword_scores[i]), keyword_rank=rank + 1)
                for rank, i in enumerate(fused)
            ]
            return hits
        if strategy == "dense":
            fused = dense_ranked[:top_k]
            return [
                Hit(chunk=self.chunks[i], score=float(dense_scores[i]), dense_rank=rank + 1)
                for rank, i in enumerate(fused)
            ]
        if strategy == "embedding":
            return self._embedding_hits(query, candidate_ids, top_k)

        embed_ranked = self._embedding_ranked(query, candidate_ids) if strategy in {"hybrid_embed", "hybrid_rerank"} else []
        rrf: dict[int, float] = {}
        keyword_rank = {idx: rank + 1 for rank, idx in enumerate(keyword_ranked)}
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_ranked)}
        embed_rank = {idx: rank + 1 for rank, idx in enumerate(embed_ranked)}
        for idx in set(keyword_ranked) | set(dense_ranked) | set(embed_ranked):
            score = 0.0
            if idx in keyword_rank:
                score += 1.0 / (60 + keyword_rank[idx])
            if idx in dense_rank:
                score += 1.0 / (60 + dense_rank[idx])
            if idx in embed_rank:
                score += 1.0 / (60 + embed_rank[idx])
            rrf[idx] = score
        fused_ids = sorted(rrf, key=rrf.get, reverse=True)[:TOP_K_RETRIEVE]
        hits = [
            Hit(
                chunk=self.chunks[i],
                score=rrf[i],
                keyword_rank=keyword_rank.get(i),
                dense_rank=dense_rank.get(i),
            )
            for i in fused_ids
        ]
        if strategy == "hybrid":
            return hits[:top_k]
        reranked = self.rerank(query, hits)
        return self._ensure_text_mix(query, reranked, top_k)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if reranker_available() and hits:
            scores = rerank_pairs(query, [self._search_text(hit.chunk) for hit in hits])
            reranked = []
            for hit, score in zip(hits, scores):
                hit.rerank_score = score
                reranked.append(hit)
            reranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
            return reranked
        return self._heuristic_rerank(query, hits)

    def _heuristic_rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        query_tokens = set(tokenize(query))
        wants_numbers = bool(NUMBER_RE.search(query)) or any(
            word in query.lower()
            for word in ("margin", "revenue", "income", "capex", "sales", "eps", "cash", "how much")
        )
        wants_drivers = any(
            word in query.lower()
            for word in ("drove", "driven", "why", "because", "management", "outlook", "said")
        )
        reranked: list[Hit] = []
        for hit in hits:
            text = self._search_text(hit.chunk)
            tokens = set(tokenize(text))
            overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
            score = hit.score + 0.35 * overlap
            if wants_numbers and hit.chunk.get("chunk_type") == "table":
                score += 0.18
            if wants_drivers and "discussion" in (hit.chunk.get("section") or "").lower():
                score += 0.12
            if wants_drivers and hit.chunk.get("chunk_type") == "text":
                score += 0.12
            wants_quarter = bool(re.search(r"\bq[1-4]\b|\bquarter\b|10-q|three months|nine months", query.lower()))
            if hit.chunk.get("form") == "10-K":
                score += 0.04 if wants_quarter else 0.14
            if not wants_quarter and hit.chunk.get("form") == "10-Q":
                score -= 0.08
            if "percentage" in text.lower() and "margin" in query.lower():
                score += 0.1
            years = re.findall(r"20\d{2}", query)
            if years and any(year in text for year in years):
                score += 0.08
            if "latest" in query.lower() and hit.chunk.get("form") == "10-K":
                latest_year = self._latest_10k_year(hit.chunk.get("ticker"))
                if latest_year and hit.chunk.get("fiscal_year") == latest_year:
                    score += 0.16
            hit.rerank_score = score
            reranked.append(hit)
        reranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return reranked

    def _ensure_text_mix(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        selected = hits[:top_k]
        wants_drivers = any(
            word in query.lower()
            for word in ("drove", "driven", "why", "because", "management", "outlook", "said")
        )
        if not wants_drivers:
            return selected
        text_hits = [hit for hit in hits if hit.chunk.get("chunk_type") == "text"]
        if sum(1 for hit in selected if hit.chunk.get("chunk_type") == "text") >= 2:
            return selected
        extras = [hit for hit in text_hits if hit not in selected][:2]
        mixed = selected[: max(0, top_k - len(extras))] + extras
        return mixed[:top_k]

    def _build_embeddings(self) -> None:
        if not embeddings_available() or not self.chunks:
            self.chroma = None
            return
        path = INDEX_DIR / self.index_name / "chroma"
        path.mkdir(parents=True, exist_ok=True)
        client = chroma_client(str(path))
        name = f"chunks_{self.index_name}"
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001
            pass
        collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        texts = [self._search_text(chunk) for chunk in self.chunks]
        batch = 64
        for start in range(0, len(texts), batch):
            piece = texts[start : start + batch]
            ids = [f"{i}:{self.chunks[i]['id']}" for i in range(start, start + len(piece))]
            collection.add(ids=ids, embeddings=embed_texts(piece), documents=piece)
        self.chroma = collection

    def _load_embeddings(self) -> None:
        if not embeddings_available():
            self.chroma = None
            return
        path = INDEX_DIR / self.index_name / "chroma"
        if not path.exists():
            self._build_embeddings()
            return
        try:
            client = chroma_client(str(path))
            self.chroma = client.get_collection(f"chunks_{self.index_name}")
            if self.chroma.count() != len(self.chunks):
                self._build_embeddings()
        except Exception:  # noqa: BLE001
            self._build_embeddings()

    def _embedding_ranked(self, query: str, candidate_ids: list[int]) -> list[int]:
        if self.chroma is None:
            return []
        allowed = set(candidate_ids)
        try:
            count = self.chroma.count()
        except Exception:  # noqa: BLE001
            self._load_embeddings()
            if self.chroma is None:
                return []
            count = self.chroma.count()
        result = self.chroma.query(query_embeddings=embed_texts([query]), n_results=min(TOP_K_RETRIEVE * 2, max(1, count)))
        ranked = []
        for chroma_id in (result.get("ids") or [[]])[0]:
            try:
                index = int(str(chroma_id).split(":", 1)[0])
            except ValueError:
                continue
            if index in allowed:
                ranked.append(index)
            if len(ranked) >= TOP_K_RETRIEVE:
                break
        return ranked

    def _embedding_hits(self, query: str, candidate_ids: list[int], top_k: int) -> list[Hit]:
        ranked = self._embedding_ranked(query, candidate_ids)[:top_k]
        return [
            Hit(chunk=self.chunks[i], score=float(TOP_K_RETRIEVE - rank), dense_rank=rank + 1)
            for rank, i in enumerate(ranked)
        ]

    def _dense_scores(self, query: str) -> np.ndarray:
        assert self.vectorizer is not None and self.dense is not None
        query_tfidf = self.vectorizer.transform([query])
        if self.svd is not None:
            query_vec = normalize(self.svd.transform(query_tfidf))
        else:
            query_vec = normalize(query_tfidf.toarray())
        return (self.dense @ query_vec[0]).astype(float)

    @staticmethod
    def _search_text(chunk: dict) -> str:
        return " ".join(
            [
                chunk.get("ticker") or "",
                chunk.get("company") or "",
                chunk.get("form") or "",
                str(chunk.get("fiscal_year") or ""),
                chunk.get("section") or "",
                chunk.get("chunk_type") or "",
                chunk.get("text") or "",
            ]
        )


INDEX = HybridIndex()
