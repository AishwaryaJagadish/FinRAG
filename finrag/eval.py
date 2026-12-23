from __future__ import annotations

import csv
import json
import random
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
    "Activision Blizzard": "ATVI",
    "Block": "SQ",
    "Coca-Cola": "KO",
    "Costco": "COST",
    "Foot Locker": "FL",
    "Kraft Heinz": "KHC",
    "Lockheed Martin": "LMT",
    "Microsoft": "MSFT",
    "Netflix": "NFLX",
    "Paypal": "PYPL",
    "Walmart": "WMT",
}

SAMPLE_SEED = 13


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


def _number_variants(value: float) -> set[str]:
    variants = {f"{value:.2f}", f"{value:.1f}".rstrip("0").rstrip("."), str(value)}
    if abs(value) >= 10:
        variants.add(str(int(round(value))))
    if abs(value) < 100:
        variants.add(str(int(round(value * 1000))))
        variants.add(f"{value * 1000:.0f}")
    return {item for item in variants if item}


def _contains_gold(text: str, answer: str) -> bool:
    gold = _gold_numbers(answer)
    haystack = text.replace(",", "")
    if gold:
        return all(any(variant in haystack for variant in _number_variants(value)) for value in gold)
    tokens = [token for token in re.findall(r"[A-Za-z]{5,}", answer.lower())[:6]]
    return bool(tokens) and sum(token in text.lower() for token in tokens) >= max(2, (len(tokens) + 1) // 2)


def sample_questions(limit: int = 10, seed: int = SAMPLE_SEED) -> list[dict]:
    rows = [row for row in load_questions() if COMPANY_TICKERS.get(row["company"])]
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for row in rows:
        by_type.setdefault(row.get("question_type") or "unknown", []).append(row)
    for group in by_type.values():
        rng.shuffle(group)
    types = sorted(by_type)
    picked: list[dict] = []
    used_companies: set[str] = set()
    used_ids: set[str] = set()
    while len(picked) < limit and any(by_type[name] for name in types):
        progressed = False
        for name in types:
            if len(picked) >= limit:
                break
            pool = by_type[name]
            choice = None
            for row in pool:
                if row["financebench_id"] in used_ids:
                    continue
                if row["company"] not in used_companies or len(used_companies) >= len({item["company"] for item in rows}):
                    choice = row
                    break
            if choice is None:
                choice = next((row for row in pool if row["financebench_id"] not in used_ids), None)
            if choice is None:
                continue
            picked.append(choice)
            used_ids.add(choice["financebench_id"])
            used_companies.add(choice["company"])
            progressed = True
        if not progressed:
            break
    return picked


def _plain_llm(question: str) -> dict:
    status = provider_status()
    if status["provider"] == "local" or not status.get("ready"):
        return {"answer": "", "mode": "llm", "failed": True, "error": "No LLM is configured"}
    try:
        response = chat(
            [
                {"role": "system", "content": "Answer the financial question briefly. If you do not know, say so."},
                {"role": "user", "content": question},
            ]
        )
        answer = (response.get("content") or "").strip()
        if not answer:
            return {"answer": "", "mode": "llm", "failed": True, "error": "The model returned an empty answer"}
        return {"answer": answer, "mode": "llm", "failed": False, "error": ""}
    except Exception as exc:  # noqa: BLE001
        return {"answer": "", "mode": "llm", "failed": True, "error": str(exc)}


def _basic_rag_answer(question: str, hits: list) -> dict:
    evidence = "\n\n".join(hit.chunk.get("text") or "" for hit in hits)
    status = provider_status()
    if status.get("agent"):
        try:
            response = chat(
                [
                    {
                        "role": "system",
                        "content": "Answer only from the retrieved passages. If the passages do not contain the answer, say so.",
                    },
                    {"role": "user", "content": f"Question: {question}\n\nPassages:\n{evidence}"},
                ]
            )
            answer = (response.get("content") or "").strip()
            if not answer:
                return {"answer": "", "mode": "llm", "failed": True, "error": "The model returned an empty answer"}
            return {"answer": answer, "mode": "llm", "failed": False, "error": ""}
        except Exception as exc:  # noqa: BLE001
            return {"answer": "", "mode": "llm", "failed": True, "error": str(exc)}
    snippet = evidence[:500]
    return {"answer": snippet, "mode": "no-LLM", "failed": False, "error": ""}


def run_eval(limit: int = 10, company: str | None = None, seed: int = SAMPLE_SEED) -> dict:
    rows = load_questions(company)
    rows = [row for row in rows if COMPANY_TICKERS.get(row["company"])]
    if company:
        rows = rows[:limit]
    else:
        rows = sample_questions(limit=limit, seed=seed)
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
    csv_rows = []
    for row in rows:
        ticker = COMPANY_TICKERS.get(row["company"])
        question = row["question"]
        gold = row["answer"]
        plain = _plain_llm(question)
        basic_hits = naive.search(question, ticker=ticker, strategy="dense", top_k=5)
        keyword_hits = INDEX.search(question, ticker=ticker, strategy="keyword", top_k=5)
        embed_hits = INDEX.search(question, ticker=ticker, strategy="embedding", top_k=5)
        hybrid_hits = INDEX.search(question, ticker=ticker, strategy="hybrid_rerank", top_k=5)
        basic = _basic_rag_answer(question, basic_hits)
        finrag = answer_question(
            question,
            ticker=ticker,
            strategy="hybrid_rerank",
            prefer_agent=True,
            allow_fallback=False,
        )
        basic_text = "\n".join(hit.chunk["text"] for hit in basic_hits)
        keyword_text = "\n".join(hit.chunk["text"] for hit in keyword_hits)
        embed_text = "\n".join(hit.chunk["text"] for hit in embed_hits)
        hybrid_text = "\n".join(hit.chunk["text"] for hit in hybrid_hits)
        finrag_answer = "" if finrag.get("failed") else (finrag.get("answer") or "")
        basic_answer = "" if basic.get("failed") else (basic.get("answer") or "")
        plain_answer = "" if plain.get("failed") else (plain.get("answer") or "")
        item = {
            "id": row["financebench_id"],
            "company": row["company"],
            "ticker": ticker,
            "question_type": row.get("question_type"),
            "question": question,
            "gold": gold,
            "plain_llm_hit": False if plain.get("failed") else _contains_gold(plain_answer, gold),
            "basic_rag_retrieval_hit": _contains_gold(basic_text, gold),
            "basic_rag_hit": False if basic.get("failed") else _contains_gold(basic_answer, gold),
            "keyword_retrieval_hit": _contains_gold(keyword_text, gold),
            "embedding_retrieval_hit": _contains_gold(embed_text, gold) if embed_hits else None,
            "finrag_retrieval_hit": _contains_gold(hybrid_text, gold),
            "finrag_hit": False if finrag.get("failed") else _contains_gold(finrag_answer, gold),
            "plain_mode": plain.get("mode"),
            "basic_mode": basic.get("mode"),
            "finrag_mode": finrag.get("mode"),
            "plain_failed": bool(plain.get("failed")),
            "basic_failed": bool(basic.get("failed")),
            "finrag_failed": bool(finrag.get("failed")),
            "plain_answer": plain.get("answer"),
            "basic_answer": basic.get("answer"),
            "finrag_answer": finrag.get("answer"),
            "citation_ok": finrag.get("citation_ok"),
            "citation_flag": finrag.get("citation_flag"),
            "plain_error": plain.get("error"),
            "basic_error": basic.get("error"),
            "finrag_error": finrag.get("error"),
        }
        results.append(item)
        for system, mode, failed, retrieval_hit, answer_hit, answer in (
            ("llm_only", plain.get("mode"), plain.get("failed"), None, item["plain_llm_hit"], plain.get("answer")),
            ("basic_rag", basic.get("mode"), basic.get("failed"), item["basic_rag_retrieval_hit"], item["basic_rag_hit"], basic.get("answer")),
            ("finrag", finrag.get("mode"), finrag.get("failed"), item["finrag_retrieval_hit"], item["finrag_hit"], finrag.get("answer")),
        ):
            csv_rows.append(
                {
                    "id": item["id"],
                    "company": item["company"],
                    "ticker": ticker,
                    "question_type": item["question_type"],
                    "question": question,
                    "gold": gold,
                    "system": system,
                    "mode": mode,
                    "failed": failed,
                    "retrieval_hit": retrieval_hit,
                    "answer_hit": answer_hit,
                    "answer": answer,
                    "citation_ok": item["citation_ok"] if system == "finrag" else "",
                    "citation_flag": item["citation_flag"] if system == "finrag" else "",
                }
            )

    load_default_index()
    csv_path = EVAL_DIR / "financebench_sample.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()) if csv_rows else ["id"])
        writer.writeheader()
        writer.writerows(csv_rows)
    summary = {
        "n": len(results),
        "seed": seed,
        "company": company,
        "plain_llm": _rate(results, "plain_llm_hit"),
        "basic_rag_retrieval": _rate(results, "basic_rag_retrieval_hit"),
        "basic_rag": _rate(results, "basic_rag_hit"),
        "keyword_retrieval": _rate(results, "keyword_retrieval_hit"),
        "embedding_retrieval": _rate(results, "embedding_retrieval_hit"),
        "finrag_retrieval": _rate(results, "finrag_retrieval_hit"),
        "finrag": _rate(results, "finrag_hit"),
        "csv": str(csv_path),
        "note": (
            "10-question sample, not a full FinanceBench score. "
            "A hit means every gold number appears in the output. "
            "Retrieval and answers are scored separately. "
            "If an LLM call fails, that answer is a miss and is not replaced by the no-LLM path."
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
            "No-LLM demo check, 12 questions. A hit means every gold figure from the loaded filing appears in the output. "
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
