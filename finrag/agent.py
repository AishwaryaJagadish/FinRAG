from __future__ import annotations

import json
import re
from typing import Any

from finrag.edgar import EdgarClient
from finrag.llm import chat, provider_status
from finrag.retrieve import INDEX, Hit
from finrag.tools import (
    TOOL_SCHEMAS,
    CalcError,
    calculate,
    find_row_values,
    margin,
    pct_change,
)

SYSTEM_PROMPT = """You are FinRAG, a financial analyst assistant.
Answer only from retrieved SEC filing evidence.
Every number in the answer must include a page-level citation like [AAPL 10-K FY2024 Item 8 p.32].
Use the calculate, percent_change, and margin tools for arithmetic. Do not guess calculations.
If the filings do not contain the answer, say so.
Keep the answer concise and show the calculation steps.
"""


def answer_question(question: str, ticker: str | None = None, strategy: str = "hybrid_rerank") -> dict[str, Any]:
    detected = ticker.upper() if ticker else _detect_ticker(question)
    hits = INDEX.search(question, ticker=detected, strategy=strategy, top_k=8)
    status = provider_status()
    if status["provider"] in {"openai", "ollama"}:
        try:
            result = _llm_answer(question, detected, hits)
            result["provider"] = status
            result["pipeline"] = _pipeline_payload(detected, hits, strategy)
            return result
        except Exception as exc:  # noqa: BLE001
            local = _local_answer(question, detected, hits)
            local["provider"] = {**status, "fallback": str(exc)}
            local["pipeline"] = _pipeline_payload(detected, hits, strategy)
            return local
    result = _local_answer(question, detected, hits)
    result["provider"] = status
    result["pipeline"] = _pipeline_payload(detected, hits, strategy)
    return result


def _pipeline_payload(ticker: str | None, hits: list[Hit], strategy: str) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "strategy": strategy,
        "retrieved": len(hits),
        "tables": sum(1 for hit in hits if hit.chunk.get("chunk_type") == "table"),
        "pages": sorted({hit.chunk.get("page") for hit in hits if hit.chunk.get("page")}),
    }


def _detect_ticker(question: str) -> str | None:
    indexed = INDEX.indexed_tickers()
    client = EdgarClient()
    try:
        found = client.detect_tickers(question)
    finally:
        client.close()
    for ticker in found:
        if not indexed or ticker in indexed:
            return ticker
    if len(indexed) == 1:
        return indexed[0]
    return found[0] if found else None


def _llm_answer(question: str, ticker: str | None, hits: list[Hit]) -> dict[str, Any]:
    evidence = _format_evidence(hits)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Ticker hint: {ticker or 'unknown'}\n\n"
                f"Retrieved evidence:\n{evidence}"
            ),
        },
    ]
    calculations: list[dict[str, Any]] = []
    citations = [_citation_payload(hit) for hit in hits]
    for _ in range(4):
        response = chat(messages, tools=TOOL_SCHEMAS)
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            return {
                "answer": response.get("content") or "",
                "citations": citations,
                "evidence": [_evidence_payload(hit) for hit in hits],
                "calculations": calculations,
                "ticker": ticker,
            }
        messages.append(
            {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": tool_calls,
            }
        )
        for call in tool_calls:
            name = call["function"]["name"]
            arguments = json.loads(call["function"].get("arguments") or "{}")
            output = _run_tool(name, arguments, ticker)
            if name in {"calculate", "percent_change", "margin"}:
                calculations.append(output if isinstance(output, dict) else {"result": output})
            if name == "search_filings" and isinstance(output, list):
                citations = output
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": json.dumps(output)[:12000],
                }
            )
    return {
        "answer": "I retrieved the filings but could not finish a cited answer.",
        "citations": citations,
        "evidence": [_evidence_payload(hit) for hit in hits],
        "calculations": calculations,
        "ticker": ticker,
    }


def _run_tool(name: str, arguments: dict[str, Any], ticker: str | None) -> Any:
    if name == "search_filings":
        hits = INDEX.search(
            arguments.get("query") or "",
            ticker=arguments.get("ticker") or ticker,
            strategy="hybrid_rerank",
        )
        return [_evidence_payload(hit) for hit in hits]
    if name == "calculate":
        return calculate(arguments["expression"])
    if name == "percent_change":
        return pct_change(float(arguments["old"]), float(arguments["new"]))
    if name == "margin":
        return margin(float(arguments["numerator"]), float(arguments["denominator"]))
    raise ValueError(f"Unknown tool: {name}")


def _local_answer(question: str, ticker: str | None, hits: list[Hit]) -> dict[str, Any]:
    calculations: list[dict[str, Any]] = []
    lowered = question.lower()
    extracted = _extract_metric_series(question, hits)
    if extracted is None and ticker:
        extra = INDEX.search(question + " gross margin percentage", ticker=ticker, strategy="hybrid_rerank", top_k=8)
        extracted = _extract_metric_series(question, extra)
        if extra:
            hits = _merge_hits(hits, extra)
    narrative = _driver_sentences(hits)
    answer_parts: list[str] = []

    if extracted:
        series = dict(extracted["series"])
        citation = extracted["citation"]
        if any(word in lowered for word in ("capital expenditure", "capex")):
            series = {year: abs(value) for year, value in series.items()}
        if "billion" in lowered and series and max(abs(value) for value in series.values()) > 100:
            series = {year: value / 1000 for year, value in series.items()}
        years = sorted(series)
        suffix = "%" if "margin" in lowered else ""
        if "billion" in lowered:
            suffix = " billion"
        answer_parts.append(
            f"{extracted['label']} from the filings: "
            + ", ".join(f"FY{year} = {series[year]:,.2f}{suffix}" for year in years)
            + f" [{citation}]."
        )
        if len(years) >= 2 and any(word in lowered for word in ("change", "changed", "over", "trend", "last")):
            old_year, new_year = years[0], years[-1]
            try:
                point_change = calculate(f"{series[new_year]} - {series[old_year]}")
                calculations.append({**point_change, "detail": f"{series[new_year]} - {series[old_year]}"})
                direction = "increased" if point_change["result"] >= 0 else "decreased"
                unit = " percentage points" if "margin" in lowered or max(series.values()) <= 100 else ""
                answer_parts.append(
                    f"From FY{old_year} to FY{new_year}, the figure {direction} by "
                    f"{abs(point_change['result']):.2f}{unit} using the calculator "
                    f"({series[new_year]} - {series[old_year]}) [{citation}]."
                )
                if "margin" not in lowered:
                    change = pct_change(series[old_year], series[new_year])
                    calculations.append(
                        {
                            **change,
                            "detail": f"({series[new_year]} - {series[old_year]}) / {series[old_year]} * 100",
                        }
                    )
                    answer_parts.append(
                        f"That is a {change['result']:.2f}% change from the FY{old_year} base."
                    )
            except CalcError:
                pass
        if "margin" in lowered and extracted.get("computed_margin"):
            answer_parts.append(extracted["computed_margin"])
            calculations.extend(extracted.get("margin_calcs") or [])

    if narrative:
        answer_parts.append("Management commentary: " + " ".join(narrative[:3]))

    if not answer_parts:
        snippets = []
        for hit in hits[:3]:
            snippet = re.sub(r"\s+", " ", hit.chunk["text"])[:320]
            snippets.append(f"{snippet} [{hit.citation()}]")
        answer_parts.append(
            "Here are the most relevant filing passages. "
            + " ".join(snippets)
            if snippets
            else "No indexed filings matched this question. Ingest a ticker first."
        )

    return {
        "answer": " ".join(answer_parts),
        "citations": [_citation_payload(hit) for hit in hits],
        "evidence": [_evidence_payload(hit) for hit in hits],
        "calculations": calculations,
        "ticker": ticker,
        "extracted": extracted,
    }


def _extract_metric_series(question: str, hits: list[Hit]) -> dict[str, Any] | None:
    labels = _candidate_labels(question)
    table_hits = [hit for hit in hits if hit.chunk.get("chunk_type") == "table"] or hits
    table_hits = sorted(table_hits, key=lambda hit: (hit.chunk.get("form") != "10-K", -(hit.chunk.get("fiscal_year") or 0)))
    wants_margin = "margin" in question.lower()
    preferred_labels = labels
    if wants_margin:
        if "services" in question.lower():
            preferred_labels = ["services"]
        elif "operating" in question.lower():
            preferred_labels = ["operating"]
        else:
            preferred_labels = ["gross margin percentage", "total gross margin percentage", "products"]

    for hit in table_hits:
        text = hit.chunk["text"]
        if wants_margin and "percentage" not in text.lower() and "%" not in text:
            continue
        found = find_row_values(text, preferred_labels)
        if found and found.get("by_year"):
            series = {year: value for year, value in found["by_year"].items() if value is not None}
            if wants_margin and series and max(abs(v) for v in series.values()) > 100:
                continue
            return {
                "label": found["label"] + (" margin" if wants_margin and "margin" not in found["label"].lower() else ""),
                "series": series,
                "citation": hit.citation(),
            }

    if not labels:
        return None
    for hit in table_hits:
        found = find_row_values(hit.chunk["text"], labels)
        if found and found.get("by_year"):
            return {
                "label": found["label"],
                "series": {year: value for year, value in found["by_year"].items() if value is not None},
                "citation": hit.citation(),
            }
    return None


def _candidate_labels(question: str) -> list[str]:
    lowered = question.lower()
    labels = []
    mapping = {
        "services margin": ["services gross margin", "services"],
        "gross margin": ["gross margin", "gross margin percentage"],
        "operating margin": ["operating margin", "operating income margin"],
        "capital expenditure": ["purchases of property", "capital expenditure", "payments for acquisition of property", "purchases of property, plant and equipment"],
        "capex": ["purchases of property", "capital expenditure"],
        "ppne": ["property, plant and equipment — net", "property, plant and equipment - net", "property, plant and equipment, net", "property, plant and equipment net"],
        "pp&e": ["property, plant and equipment — net", "property, plant and equipment"],
        "net sales": ["net sales", "total net sales"],
        "revenue": ["net sales", "total net sales", "revenue", "total revenue"],
        "net income": ["net income"],
        "cash": ["cash and cash equivalents"],
        "r&d": ["research and development"],
    }
    for key, values in mapping.items():
        if key in lowered:
            labels.extend(values)
    return labels


def _driver_sentences(hits: list[Hit]) -> list[str]:
    sentences: list[str] = []
    splitter = re.compile(r"(?<!\bU\.S)(?<!\bNo)(?<=[.!?])\s+")
    keywords = ("drove", "driven", "primarily", "due to", "because", "attributed", "reflect")
    for hit in hits:
        if hit.chunk.get("chunk_type") == "table":
            continue
        text = re.sub(r"\s+", " ", hit.chunk["text"])
        for sentence in splitter.split(text):
            cleaned = sentence.strip()
            if any(word in cleaned.lower() for word in keywords) and 40 <= len(cleaned) <= 420:
                sentences.append(f"{cleaned} [{hit.citation()}]")
    # Prefer services commentary when both products and services appear.
    services = [item for item in sentences if "service" in item.lower()]
    chosen = services or sentences
    chosen.sort(key=lambda item: max([int(year) for year in re.findall(r"FY(20\d{2})", item)] or [0]), reverse=True)
    return chosen


def _merge_hits(primary: list[Hit], extra: list[Hit]) -> list[Hit]:
    seen = {hit.chunk["id"] for hit in primary}
    merged = list(primary)
    for hit in extra:
        if hit.chunk["id"] not in seen:
            merged.append(hit)
            seen.add(hit.chunk["id"])
    return merged


def _format_evidence(hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(f"Citation: {hit.citation()}\nType: {hit.chunk.get('chunk_type')}\n{hit.chunk['text'][:2500]}")
    return "\n\n---\n\n".join(blocks)


def _citation_payload(hit: Hit) -> dict[str, Any]:
    return {
        "label": hit.citation(),
        "ticker": hit.chunk["ticker"],
        "form": hit.chunk["form"],
        "fiscal_year": hit.chunk.get("fiscal_year"),
        "section": hit.chunk.get("section"),
        "page": hit.chunk.get("page"),
        "source_url": hit.chunk.get("source_url"),
        "chunk_id": hit.chunk.get("id"),
    }


def _evidence_payload(hit: Hit) -> dict[str, Any]:
    return {
        **_citation_payload(hit),
        "chunk_type": hit.chunk.get("chunk_type"),
        "text": hit.chunk.get("text"),
        "score": hit.rerank_score or hit.score,
        "source_url": hit.chunk.get("source_url"),
    }
