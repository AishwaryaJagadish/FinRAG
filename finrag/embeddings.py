from __future__ import annotations

from functools import lru_cache
from typing import Any

from finrag.config import EMBEDDING_MODEL, RERANK_MODEL

_embedder = None
_reranker = None
_embedder_error = ""
_reranker_error = ""


def embeddings_available() -> bool:
    return _load_embedder() is not None


def reranker_available() -> bool:
    return _load_reranker() is not None


def embedding_status() -> dict[str, Any]:
    model = _load_embedder()
    reranker = _load_reranker()
    max_tokens = None
    if model is not None:
        max_tokens = int(getattr(model, "max_seq_length", 0) or 0) or None
    return {
        "embedding_model": EMBEDDING_MODEL if model is not None else None,
        "rerank_model": RERANK_MODEL if reranker is not None else None,
        "max_seq_length": max_tokens,
        "ready": model is not None,
        "reranker_ready": reranker is not None,
        "error": _embedder_error or _reranker_error,
    }


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _load_embedder()
    if model is None:
        raise RuntimeError(_embedder_error or "Embedding model is not installed")
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [vector.tolist() for vector in vectors]


def token_length(text: str) -> int:
    model = _load_embedder()
    if model is None:
        raise RuntimeError(_embedder_error or "Embedding model is not installed")
    tokenizer = model.tokenizer
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))


def cutoff_report(texts: list[str]) -> dict[str, Any]:
    model = _load_embedder()
    if model is None:
        raise RuntimeError(_embedder_error or "Embedding model is not installed")
    limit = int(getattr(model, "max_seq_length", 512) or 512)
    lengths = [token_length(text) for text in texts]
    cut = sum(1 for length in lengths if length > limit)
    return {
        "model": EMBEDDING_MODEL,
        "max_seq_length": limit,
        "chunks": len(texts),
        "cut_off": cut,
        "max_tokens": max(lengths) if lengths else 0,
        "mean_tokens": round(sum(lengths) / len(lengths), 1) if lengths else 0,
    }


def rerank_pairs(query: str, passages: list[str]) -> list[float]:
    model = _load_reranker()
    if model is None:
        raise RuntimeError(_reranker_error or "Reranker is not installed")
    scores = model.predict([(query, passage) for passage in passages])
    return [float(score) for score in scores]


def _load_embedder():
    global _embedder, _embedder_error
    if _embedder is not None or _embedder_error:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        return _embedder
    except Exception as exc:  # noqa: BLE001
        _embedder_error = str(exc)
        return None


def _load_reranker():
    global _reranker, _reranker_error
    if _reranker is not None or _reranker_error:
        return _reranker
    try:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANK_MODEL)
        return _reranker
    except Exception as exc:  # noqa: BLE001
        _reranker_error = str(exc)
        return None


@lru_cache(maxsize=1)
def chroma_client(path: str):
    import chromadb

    return chromadb.PersistentClient(path=path)
