from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

from finrag.agent import answer_question
from finrag.config import DEMO_EVAL, DEMO_QUESTIONS, EVAL_DIR, SEC_USER_AGENT
from finrag.ingest import ingest_ticker, load_default_index, rebuild_index
from finrag.llm import chat, provider_status
from finrag.retrieve import INDEX, HybridIndex

QUESTIONS_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl"
DOCS_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_document_information.jsonl"

COMPANY_TICKERS = {
    "3M": "MMM",
    "Adobe": "ADBE",
    "AES Corporation": "AES",
    "Amazon": "AMZN",
    "Amcor": "AMCR",
    "AMD": "AMD",
    "American Express": "AXP",
    "American Water Works": "AWK",
    "Best Buy": "BBY",
    "Boeing": "BA",
    "Corning": "GLW",
    "CVS Health": "CVS",
    "General Mills": "GIS",
    "Johnson & Johnson": "JNJ",
    "JPMorgan": "JPM",
    "MGM Resorts": "MGM",
    "Nike": "NKE",
    "PepsiCo": "PEP",
    "Pfizer": "PFE",
    "Ulta Beauty": "ULTA",
    "Verizon": "VZ",
}


def download_financebench() -> tuple[Path, Path]:
    questions = EVAL_DIR / "financebench_open_source.jsonl"
    docs = EVAL_DIR / "financebench_document_information.jsonl"
    headers = {"User-Agent": SEC_USER_AGENT}
    for url, path in ((QUESTIONS_URL, questions), (DOCS_URL, docs)):
        if path.exists() and path.stat().st_size > 100:
            continue
        response = httpx.get(url, headers=headers, timeout=60.0, follow_redirects=True)
        response.raise_for_status()
        path.write_bytes(response.content)
    return questions, docs


def load_questions(company: str | None = None) -> list[dict]:
    questions_path, _ = download_financebench()
    rows = [json.loads(line) for line in questions_path.read_text().splitlines() if line.strip()]
    if company:
        rows = [row for row in rows if row["company"].lower() == company.lower()]
    return rows


def _years_for_row(row: dict) -> list[int]:
    years = {int(year) for year in re.findall(r"20\d{2}", row.get("question", "") + " " + row.get("doc_name", ""))}
    doc_name = row.get("doc_name") or ""
    match = re.search(r"(20\d{2})", doc_name)
    if match:
        years.add(int(match.group(1)))
    return sorted(years)


def latest_results() -> dict | None:
    for path in (DEMO_EVAL, EVAL_DIR / "latest_results.json"):
        if path.exists():
            return json.loads(path.read_text())
    return None


def _gold_numbers(answer: str) -> list[float]:
    values = []
    for match in re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer.replace("$", "")):
        try:
            values.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return values


def _contains_gold(text: str, answer: str) -> bool:
    gold = _gold_numbers(answer)
    haystack = text.replace(",", "")
    if gold:
        for value in gold[:3]:
            variants = {f"{value:.2f}", f"{value:.1f}".rstrip("0").rstrip("."), str(value)}
            if abs(value) >= 10:
                variants.add(str(int(round(value))))
            if abs(value) < 100:
                variants.add(str(int(round(value * 1000))))
                variants.add(f"{value * 1000:.0f}")
            if any(variant and variant in haystack for variant in variants):
                return True
        return False
    tokens = [token for token in re.findall(r"[A-Za-z]{5,}", answer.lower())[:6]]
    return bool(tokens) and sum(token in text.lower() for token in tokens) >= max(1, len(tokens) // 2)


def _plain_llm(question: str) -> str | None:
    status = provider_status()
    if status["provider"] == "local":
        return None
    response = chat(
        [
            {"role": "system", "content": "Answer the financial question briefly."},
            {"role": "user", "content": question},
        ]
    )
    return response.get("content") or ""


def run_eval(limit: int = 8, company: str | None = None) -> dict:
    rows = load_questions(company)[:limit]
    ingested: set[str] = set()
    for row in rows:
        ticker = COMPANY_TICKERS.get(row["company"])
        years = _years_for_row(row)
        forms = ("10-Q",) if "10Q" in (row.get("doc_name") or "").upper() else ("10-K",)
        key = f"{ticker}:{forms[0]}:{','.join(str(year) for year in years)}"
        if ticker and key not in ingested:
            ingest_ticker(ticker, forms=forms, limit_per_form=4, rebuild=False, years=years or None)
            ingested.add(key)

    rebuild_index(mode="finrag", name="default")
    rebuild_index(mode="naive", name="naive")
    naive = HybridIndex()
    naive.load("naive")
    load_default_index()

    results = []
    for row in rows:
        ticker = COMPANY_TICKERS.get(row["company"])
        question = row["question"]
        gold = row["answer"]
        plain = _plain_llm(question)
        basic_hits = naive.search(question, ticker=ticker, strategy="dense", top_k=5)
        keyword_hits = naive.search(question, ticker=ticker, strategy="keyword", top_k=5)
        basic_text = "\n".join(hit.chunk["text"] for hit in basic_hits)
        keyword_text = "\n".join(hit.chunk["text"] for hit in keyword_hits)
        finrag = answer_question(question, ticker=ticker, strategy="hybrid_rerank")
        evidence_text = "\n".join(item.get("text", "") for item in finrag.get("evidence", []))
        results.append(
            {
                "id": row["financebench_id"],
                "company": row["company"],
                "ticker": ticker,
                "question": question,
                "gold": gold,
                "plain_llm_hit": None if plain is None else _contains_gold(plain, gold),
                "basic_rag_hit": _contains_gold(basic_text, gold),
                "keyword_rag_hit": _contains_gold(keyword_text, gold),
                "finrag_retrieval_hit": _contains_gold(evidence_text, gold),
                "finrag_hit": _contains_gold(finrag.get("answer", ""), gold),
                "finrag_answer": finrag.get("answer"),
            }
        )

    load_default_index()
    summary = {
        "n": len(results),
        "company": company,
        "plain_llm": _rate(results, "plain_llm_hit"),
        "basic_rag": _rate(results, "basic_rag_hit"),
        "keyword_rag": _rate(results, "keyword_rag_hit"),
        "finrag_retrieval": _rate(results, "finrag_retrieval_hit"),
        "finrag": _rate(results, "finrag_hit"),
        "note": (
            "A hit means the gold figure, or the distinctive answer tokens, appear in the output. "
            "Basic RAG uses fixed-size chunks and dense retrieval only. "
            "FinRAG uses table-aware chunks, hybrid retrieval, reranking, and calculator tools. "
            "finrag_retrieval scores retrieved evidence; finrag scores the final answer."
        ),
        "results": results,
    }
    (EVAL_DIR / "latest_results.json").write_text(json.dumps(summary, indent=2))
    return summary


def _normalize_number(value: str) -> str:
    cleaned = value.replace(",", "").replace("$", "").strip()
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    try:
        number = float(cleaned)
    except ValueError:
        return cleaned
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _answer_has_gold(text: str, gold: list[str]) -> bool:
    haystack = text.replace(",", "").replace("$", "")
    compact = haystack.replace(".00", "")
    for item in gold:
        variants = {item, item.replace(",", ""), _normalize_number(item)}
        if item.endswith("0") and "." in item:
            variants.add(item.rstrip("0").rstrip("."))
        if not any(variant and variant in haystack or variant in compact for variant in variants):
            return False
    return True


def run_demo_eval() -> dict:
    load_default_index()
    rows = json.loads(DEMO_QUESTIONS.read_text())
    results = []
    for row in rows:
        question = row["question"]
        ticker = row["ticker"]
        gold = [str(item) for item in row["gold"]]
        retrieval_gold = [str(item) for item in row.get("retrieval_gold") or gold]
        keyword_hits = INDEX.search(question, ticker=ticker, strategy="keyword", top_k=5)
        hybrid_hits = INDEX.search(question, ticker=ticker, strategy="hybrid_rerank", top_k=5)
        answered = answer_question(question, ticker=ticker, prefer_agent=False)
        keyword_text = "\n".join(hit.chunk.get("text") or "" for hit in keyword_hits)
        hybrid_text = "\n".join(hit.chunk.get("text") or "" for hit in hybrid_hits)
        answer = answered.get("answer") or ""
        results.append(
            {
                "id": row["id"],
                "ticker": ticker,
                "question": question,
                "gold": gold,
                "keyword_rag_hit": _answer_has_gold(keyword_text, retrieval_gold),
                "finrag_retrieval_hit": _answer_has_gold(hybrid_text, retrieval_gold),
                "finrag_hit": _answer_has_gold(answer, gold),
                "finrag_answer": answer,
                "citation": (answered.get("citations") or [{}])[0].get("label"),
            }
        )
    summary = {
        "n": len(results),
        "company": "Apple, 3M, and Microsoft",
        "basic_rag": _rate(results, "keyword_rag_hit"),
        "keyword_rag": _rate(results, "keyword_rag_hit"),
        "finrag_retrieval": _rate(results, "finrag_retrieval_hit"),
        "finrag": _rate(results, "finrag_hit"),
        "note": (
            "A hit means every gold figure from the loaded filing appears in the output. "
            "Keyword scores retrieved passages. FinRAG scores the cited answer."
        ),
        "results": results,
    }
    DEMO_EVAL.write_text(json.dumps(summary, indent=2))
    return summary


def _rate(rows: list[dict], key: str) -> float | None:
    scored = [row[key] for row in rows if row[key] is not None]
    if not scored:
        return None
    return round(sum(1 for value in scored if value) / len(scored), 3)
