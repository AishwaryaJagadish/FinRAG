from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

from finrag.agent import answer_question
from finrag.config import EVAL_DIR, SEC_USER_AGENT
from finrag.ingest import ingest_ticker, load_default_index
from finrag.llm import chat, provider_status
from finrag.retrieve import INDEX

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
        return any(str(int(value)) in haystack or f"{value:.2f}" in haystack or str(value) in haystack for value in gold[:3])
    tokens = [token for token in re.findall(r"[A-Za-z]{5,}", answer.lower())[:6]]
    return bool(tokens) and sum(token in text.lower() for token in tokens) >= max(1, len(tokens) // 2)


def _plain_llm(question: str) -> str:
    status = provider_status()
    if status["provider"] == "local":
        return "No model configured; plain LLM baseline skipped."
    response = chat(
        [
            {"role": "system", "content": "Answer the financial question briefly."},
            {"role": "user", "content": question},
        ]
    )
    return response.get("content") or ""


def run_eval(limit: int = 8, company: str | None = None) -> dict:
    rows = load_questions(company)[:limit]
    results = []
    ingested: set[str] = set()
    for row in rows:
        ticker = COMPANY_TICKERS.get(row["company"])
        if ticker and ticker not in ingested:
            ingest_ticker(ticker, forms=("10-K", "10-Q"), limit_per_form=4)
            ingested.add(ticker)
        load_default_index()
        question = row["question"]
        gold = row["answer"]
        plain = _plain_llm(question)
        basic_hits = INDEX.search(question, ticker=ticker, strategy="dense", top_k=5)
        basic_text = "\n".join(hit.chunk["text"] for hit in basic_hits)
        finrag = answer_question(question, ticker=ticker, strategy="hybrid_rerank")
        finrag_text = finrag.get("answer", "") + "\n" + "\n".join(item.get("text", "") for item in finrag.get("evidence", []))
        results.append(
            {
                "id": row["financebench_id"],
                "company": row["company"],
                "question": question,
                "gold": gold,
                "plain_llm_hit": _contains_gold(plain, gold),
                "basic_rag_hit": _contains_gold(basic_text, gold),
                "finrag_hit": _contains_gold(finrag_text, gold),
                "finrag_answer": finrag.get("answer"),
            }
        )
    summary = {
        "n": len(results),
        "plain_llm": _rate(results, "plain_llm_hit"),
        "basic_rag": _rate(results, "basic_rag_hit"),
        "finrag": _rate(results, "finrag_hit"),
        "results": results,
    }
    (EVAL_DIR / "latest_results.json").write_text(json.dumps(summary, indent=2))
    return summary


def _rate(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(1 for row in rows if row[key]) / len(rows), 3)
