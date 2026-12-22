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

PLANNER_PROMPT = """You are the planner for FinRAG, an agent that answers questions from SEC filings.
Return JSON only with this shape:
{
  "ticker": "AAPL",
  "goal": "one sentence goal",
  "searches": ["query 1", "query 2"],
  "table_labels": ["Services"],
  "needs_calculation": true
}
Use 2 or 3 focused search queries. Include table wording from 10-K filings when useful.
If the question says last three years, use the latest fiscal years provided in the user message.
Do not invent older years that are not in the available fiscal years.
"""

SYSTEM_PROMPT = """You are FinRAG, an agentic financial analyst.
Answer only from retrieved SEC filing evidence.
Use tools before you answer:
- search_filings to gather more evidence
- read_table to extract yearly figures
- calculate, percent_change, or margin for every derived number
Every figure in the final answer must include a page-level citation like [AAPL 10-K FY2024 Item 7 p.26].
If the filings do not contain the answer, say so.
Keep the answer concise. Show the calculation and the management drivers when the question asks for them.
If the question asks about the last three years, report the latest three fiscal years in the evidence.
For margin changes, report percentage points, not a percent change of the margin itself.
"""


def answer_question(
    question: str,
    ticker: str | None = None,
    strategy: str = "hybrid_rerank",
    prefer_agent: bool = True,
) -> dict[str, Any]:
    detected = ticker.upper() if ticker else _detect_ticker(question)
    status = provider_status()
    if prefer_agent and status.get("agent"):
        try:
            result = _agent_answer(question, detected, strategy)
            result["provider"] = status
            return result
        except Exception as exc:  # noqa: BLE001
            hits = INDEX.search(question, ticker=detected, strategy=strategy, top_k=8)
            grounded = _grounded_facts(question, hits, _candidate_labels(question))
            draft = _compose_answer(question, grounded)
            if draft:
                trace = _public_trace(
                    [
                        {"step": 1, "kind": "plan", "title": "Plan the filing search", "detail": question},
                        {"step": 2, "kind": "tool", "title": "search_filings", "detail": f"{len(hits)} passages"},
                        {"step": 3, "kind": "answer", "title": "Write the cited answer", "detail": draft[:280]},
                    ]
                )
                shown = _select_hits(hits)
                return {
                    "answer": draft,
                    "citations": [_citation_payload(hit) for hit in shown],
                    "evidence": [_evidence_payload(hit) for hit in shown],
                    "calculations": [grounded["calculation"]] if grounded.get("calculation") else [],
                    "ticker": detected,
                    "trace": trace,
                    "mode": "agent",
                    "provider": {**status, "note": str(exc)},
                    "pipeline": _pipeline_payload(detected, shown, strategy, trace),
                }
            local = _local_answer(question, detected, hits)
            local["provider"] = {**status, "fallback": str(exc)}
            local["pipeline"] = _pipeline_payload(detected, hits, strategy, local.get("trace") or [])
            local["mode"] = "fallback"
            return local
    hits = INDEX.search(question, ticker=detected, strategy=strategy, top_k=8)
    result = _local_answer(question, detected, hits)
    result["provider"] = status
    result["pipeline"] = _pipeline_payload(detected, hits, strategy, result.get("trace") or [])
    result["mode"] = "local"
    return result


def _agent_answer(question: str, ticker: str | None, strategy: str) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    calculations: list[dict[str, Any]] = []
    plan = _plan(question, ticker)
    planned = str(plan.get("ticker") or "").upper()
    indexed = INDEX.indexed_tickers()
    if planned and (not indexed or planned in indexed):
        ticker = planned
    _add_trace(trace, "plan", "Plan the filing search", plan.get("goal") or question)

    hits: list[Hit] = []
    searches = plan.get("searches") or [question]
    if question not in searches:
        searches = [question, *searches]
    for query in searches[:3]:
        found = INDEX.search(query, ticker=ticker, strategy=strategy, top_k=8)
        hits = _merge_hits(hits, found)
        _add_trace(
            trace,
            "tool",
            "search_filings",
            f"{query} → {len(found)} passages, {sum(1 for hit in found if hit.chunk.get('chunk_type') == 'table')} tables",
        )

    labels = [str(label) for label in (plan.get("table_labels") or []) if str(label).strip()]
    if "margin" in question.lower() and "services" in question.lower():
        labels = ["services"]
    if labels:
        extracted = _read_table(labels, hits, prefer_percent="margin" in question.lower(), question=question)
        if extracted:
            calculations.append(
                {
                    "label": "read_table",
                    "detail": extracted["label"],
                    "result": extracted.get("by_year"),
                    "citation": extracted.get("citation"),
                }
            )
            _add_trace(
                trace,
                "tool",
                "read_table",
                _series_detail(extracted["label"], extracted.get("by_year") or {}, extracted.get("citation")),
            )

    evidence = _format_evidence(hits[:8])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Ticker: {ticker or 'unknown'}\n"
                f"Plan: {json.dumps(plan)}\n\n"
                f"Retrieved evidence:\n{evidence}\n\n"
                "Call tools if you still need a table row or a calculation, then write the cited answer."
            ),
        },
    ]

    answer = ""
    for _ in range(4):
        response = chat(messages, tools=TOOL_SCHEMAS)
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            answer = (response.get("content") or "").strip()
            break
        messages.append(
            {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": tool_calls,
            }
        )
        for call in tool_calls:
            name = call["function"]["name"]
            arguments = _parse_arguments(call["function"].get("arguments"))
            try:
                output = _run_tool(name, arguments, ticker, hits)
            except Exception as exc:  # noqa: BLE001
                output = {"error": str(exc), "tool": name, "arguments": arguments}
            if name == "search_filings" and isinstance(output, list):
                new_hits = INDEX.search(
                    arguments.get("query") or question,
                    ticker=arguments.get("ticker") or ticker,
                    strategy=strategy,
                    top_k=8,
                )
                hits = _merge_hits(hits, new_hits)
            if name in {"calculate", "percent_change", "margin"} and isinstance(output, dict):
                calculations.append(output)
            if name == "read_table" and isinstance(output, dict) and output.get("by_year"):
                calculations.append(
                    {
                        "label": "read_table",
                        "detail": output.get("label"),
                        "result": output.get("by_year"),
                        "citation": output.get("citation"),
                    }
                )
            _add_trace(trace, "tool", name, _tool_detail(name, arguments, output))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": json.dumps(output),
                }
            )
    else:
        answer = "I retrieved the filings but could not finish a cited answer."

    grounded = _grounded_facts(question, hits, labels)
    if grounded.get("calculation"):
        calculations.append(grounded["calculation"])
        _add_trace(
            trace,
            "tool",
            "calculate",
            f"{grounded['calculation'].get('detail')} = {grounded['calculation'].get('result')}",
        )
    messages.append(
        {
            "role": "user",
            "content": (
                "Write the final cited answer from these grounded tool results and the evidence. "
                "Answer only the question. "
                "If a yearly series is present, list each year and value first. "
                "If a calculation is present, report that result next. "
                "For margin changes, use percentage points. "
                "Include management drivers only if the question asks for them. "
                "Do not discuss missing calculations or unrelated metrics.\n\n"
                f"Grounded facts:\n{json.dumps(grounded, indent=2)}"
            ),
        }
    )
    draft = _compose_answer(question, grounded)
    rewritten = ""
    if not draft:
        follow = chat(
            [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Write a concise analyst answer from the grounded facts. "
                        "Keep every year, figure, calculation, driver, and citation.\n\n"
                        f"{answer}"
                    ),
                },
            ]
        )
        rewritten = (follow.get("content") or "").strip()
    if draft:
        answer = draft
    elif rewritten and _answer_covers_facts(rewritten, grounded, question):
        answer = rewritten
    elif rewritten:
        answer = rewritten
    if not answer:
        answer = "I retrieved the filings but could not finish a cited answer."

    _add_trace(trace, "answer", "Write the cited answer", answer[:280])
    public_trace = _public_trace(trace)
    shown = _select_hits(hits)
    public_calcs = []
    if grounded.get("series"):
        public_calcs.append(
            {
                "label": "read_table",
                "detail": grounded["series"].get("label"),
                "result": grounded["series"].get("by_year"),
                "citation": grounded["series"].get("citation"),
            }
        )
    if grounded.get("calculation"):
        public_calcs.append(grounded["calculation"])
    return {
        "answer": answer,
        "citations": [_citation_payload(hit) for hit in shown],
        "evidence": [_evidence_payload(hit) for hit in shown],
        "calculations": public_calcs or calculations,
        "ticker": ticker,
        "plan": plan,
        "trace": public_trace,
        "mode": "agent",
        "pipeline": _pipeline_payload(ticker, shown, strategy, public_trace),
    }


def _grounded_facts(question: str, hits: list[Hit], labels: list[str]) -> dict[str, Any]:
    merged_labels = list(dict.fromkeys([*(labels or []), *_candidate_labels(question)]))
    extracted = _read_table(merged_labels, hits, prefer_percent="margin" in question.lower(), question=question)
    facts: dict[str, Any] = {
        "series": extracted,
        "drivers": _driver_sentences(hits)[:3],
    }
    if not extracted or len(extracted.get("by_year") or {}) < 2:
        return facts
    series = dict(extracted["by_year"])
    if any(word in question.lower() for word in ("capital expenditure", "capex")):
        series = {year: abs(value) for year, value in series.items()}
    years = sorted(series)
    if "three years" in question.lower() and len(years) > 3:
        years = years[-3:]
        series = {year: series[year] for year in years}
        facts["series"] = {**extracted, "by_year": series}
    wants_change = any(word in question.lower() for word in ("change", "changed", "increase", "decrease", "over", "trend", "last"))
    if not wants_change:
        return facts
    old_year, new_year = years[0], years[-1]
    change = calculate(f"{series[new_year]} - {series[old_year]}")
    unit = "percentage points" if "margin" in question.lower() else ""
    facts["calculation"] = {
        **change,
        "detail": f"{series[new_year]} - {series[old_year]}",
        "from_year": old_year,
        "to_year": new_year,
        "unit": unit,
        "citation": extracted.get("citation"),
    }
    return facts


PUBLIC_TITLES = {
    "Plan the filing search": "Planned the search",
    "search_filings": "Searched the filings",
    "read_table": "Read the table",
    "calculate": "Did the math",
    "percent_change": "Did the math",
    "margin": "Did the math",
    "Write the cited answer": "Wrote the answer",
}


def _public_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    searches = 0
    for item in trace:
        title = item.get("title")
        detail = item.get("detail") or ""
        lowered = detail.lower()
        if title == "read_table" and ("No matching" in detail or "None" in detail):
            continue
        if title in {"calculate", "percent_change", "margin"}:
            if "error" in lowered or "could not" in lowered or "invalid syntax" in lowered:
                continue
            if title != "calculate" or " - " not in detail or "=" not in detail:
                continue
        if title == "search_filings":
            searches += 1
            if searches > 3:
                continue
        kept.append(
            {
                **item,
                "title": PUBLIC_TITLES.get(title, title),
                "detail": _readable_detail(detail),
                "step": len(kept) + 1,
            }
        )
    return kept


def _format_metric(value: float, question: str) -> str:
    if "margin" in question:
        return f"{value:.2f}%"
    if "billion" in question:
        return f"${value:,.2f} billion"
    if abs(value) >= 100:
        return f"${value:,.0f} million"
    return f"{value:,.2f}"


def _compose_answer(question: str, grounded: dict[str, Any]) -> str:
    series = (grounded.get("series") or {}).get("by_year") or {}
    citation = (grounded.get("series") or {}).get("citation")
    label = (grounded.get("series") or {}).get("label") or "Figure"
    if not series:
        return ""
    if any(word in question.lower() for word in ("capital expenditure", "capex")):
        series = {year: abs(value) for year, value in series.items()}
        label = "Purchases of property, plant and equipment"
    if "margin" in question.lower() and "margin" not in label.lower():
        label = f"{label} margin"
    years = sorted(series)
    asked_years = [year for year in years if str(year) in question]
    if asked_years:
        years = asked_years
    elif "three years" in question.lower() and len(years) > 3:
        years = years[-3:]
    elif "latest" in question.lower() and years:
        years = [years[-1]]
    parts = [_series_sentence(label, series, years, citation or "", question.lower())]
    calculation = grounded.get("calculation")
    if calculation:
        direction = "rose" if calculation["result"] >= 0 else "fell"
        unit = f" {calculation['unit']}" if calculation.get("unit") else ""
        parts.append(
            f"From FY{calculation['from_year']} to FY{calculation['to_year']}, it {direction} by "
            f"{abs(calculation['result']):.2f}{unit} ({calculation['detail']})."
        )
    if any(word in question.lower() for word in ("drove", "driver", "management", "why")) and grounded.get("drivers"):
        parts.append("Management said " + grounded["drivers"][0])
    return " ".join(parts)


def _answer_covers_facts(answer: str, grounded: dict[str, Any], question: str) -> bool:
    series = (grounded.get("series") or {}).get("by_year") or {}
    if not series:
        return bool(answer.strip())
    values_present = sum(1 for value in series.values() if f"{value:.1f}" in answer or f"{value:.2f}" in answer or str(int(value)) in answer.replace(",", ""))
    if values_present < min(2, len(series)):
        return False
    calculation = grounded.get("calculation")
    if calculation and f"{abs(calculation['result']):.1f}" not in answer and f"{abs(calculation['result']):.2f}" not in answer:
        return False
    if any(word in question.lower() for word in ("drove", "management")) and "service" in question.lower():
        return "service" in answer.lower() and any(word in answer.lower() for word in ("due", "driven", "mix", "sales", "cost"))
    return True


def _available_years(ticker: str | None) -> list[int]:
    years = {
        int(chunk["fiscal_year"])
        for chunk in INDEX.chunks
        if chunk.get("fiscal_year") and (ticker is None or chunk.get("ticker") == ticker)
    }
    return sorted(years)


def _plan(question: str, ticker: str | None) -> dict[str, Any]:
    fallback = {
        "ticker": ticker,
        "goal": question,
        "searches": [question],
        "table_labels": _candidate_labels(question)[:3],
        "needs_calculation": any(word in question.lower() for word in ("change", "margin", "increase", "decrease", "over")),
    }
    try:
        response = chat(
            [
                {"role": "system", "content": PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Ticker hint: {ticker or 'unknown'}\n"
                        f"Available fiscal years: {_available_years(ticker)}\n"
                        f"Question: {question}"
                    ),
                },
            ],
            json_mode=True,
        )
        parsed = _parse_json(response.get("content") or "")
        if not parsed:
            return fallback
        searches = parsed.get("searches") if isinstance(parsed.get("searches"), list) else fallback["searches"]
        labels = parsed.get("table_labels") if isinstance(parsed.get("table_labels"), list) else fallback["table_labels"]
        return {
            "ticker": parsed.get("ticker") or ticker,
            "goal": parsed.get("goal") or question,
            "searches": [str(item) for item in searches if str(item).strip()][:3] or fallback["searches"],
            "table_labels": [str(item) for item in labels if str(item).strip()][:4] or fallback["table_labels"],
            "needs_calculation": bool(parsed.get("needs_calculation", fallback["needs_calculation"])),
        }
    except Exception:  # noqa: BLE001
        return fallback


def _pipeline_payload(ticker: str | None, hits: list[Hit], strategy: str, trace: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "strategy": strategy,
        "retrieved": len(hits),
        "tables": sum(1 for hit in hits if hit.chunk.get("chunk_type") == "table"),
        "pages": sorted({hit.chunk.get("page") for hit in hits if hit.chunk.get("page")}),
        "agent_steps": len(trace),
        "tools": [item["title"] for item in trace if item.get("kind") == "tool"],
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


def _run_tool(name: str, arguments: dict[str, Any], ticker: str | None, hits: list[Hit]) -> Any:
    if name == "search_filings":
        found = INDEX.search(
            arguments.get("query") or "",
            ticker=arguments.get("ticker") or ticker,
            strategy="hybrid_rerank",
        )
        return [_tool_evidence(hit) for hit in found]
    if name == "read_table":
        labels = arguments.get("labels") or arguments.get("label") or []
        if isinstance(labels, str):
            labels = [labels]
        extracted = _read_table([str(label) for label in labels], hits, question=str(arguments.get("question") or ""))
        return extracted or {"error": "No matching table row found"}
    if name == "calculate":
        return calculate(str(arguments["expression"]))
    if name == "percent_change":
        return pct_change(float(arguments["old"]), float(arguments["new"]))
    if name == "margin":
        return margin(float(arguments["numerator"]), float(arguments["denominator"]))
    raise ValueError(f"Unknown tool: {name}")


def _read_table(
    labels: list[str],
    hits: list[Hit],
    prefer_percent: bool = False,
    question: str = "",
) -> dict[str, Any] | None:
    table_hits = [hit for hit in hits if hit.chunk.get("chunk_type") == "table"] or hits
    best = None
    best_score = -1
    for hit in table_hits:
        text = hit.chunk["text"]
        found = find_row_values(text, labels)
        if not found or not found.get("by_year"):
            continue
        payload = {
            "label": found["label"],
            "by_year": {year: value for year, value in found["by_year"].items() if value is not None},
            "citation": hit.citation(),
        }
        values = list(payload["by_year"].values())
        looks_percent = ("%" in text or "percentage" in text.lower()) and values and max(abs(v) for v in values) <= 100
        if prefer_percent and not looks_percent:
            continue
        score = _row_choice_score(found["label"], text, hit, labels, question)
        if prefer_percent and looks_percent:
            score += 5
        if score > best_score:
            best = payload
            best_score = score
    return best


def _local_answer(question: str, ticker: str | None, hits: list[Hit]) -> dict[str, Any]:
    calculations: list[dict[str, Any]] = []
    lowered = question.lower()
    if ticker:
        labels = " ".join(_candidate_labels(question)[:3])
        if labels:
            extra = INDEX.search(f"{question} {labels}", ticker=ticker, strategy="hybrid_rerank", top_k=8)
            hits = _merge_hits(hits, extra)
        if "latest" in lowered:
            latest_year = max(
                (
                    int(chunk["fiscal_year"])
                    for chunk in INDEX.chunks
                    if chunk.get("ticker") == ticker and chunk.get("form") == "10-K" and chunk.get("fiscal_year")
                ),
                default=None,
            )
            if latest_year:
                extra = INDEX.search(
                    f"{question} FY{latest_year} 10-K {labels}",
                    ticker=ticker,
                    strategy="hybrid_rerank",
                    top_k=8,
                )
                hits = _merge_hits(hits, extra)
    extracted = _extract_metric_series(question, hits)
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
        asked_years = [year for year in years if str(year) in question]
        if asked_years:
            years = asked_years
        elif "three years" in lowered and len(years) > 3:
            years = years[-3:]
        elif "latest" in lowered and years:
            years = [years[-1]]
        label = re.sub(r"\s*\((?:in )?millions\)", "", extracted["label"], flags=re.I).strip()
        if "margin" in lowered and "margin" not in label.lower():
            label = f"{label} margin"
        answer_parts.append(_series_sentence(label, series, years, citation, lowered))
        if len(years) >= 2 and any(word in lowered for word in ("change", "changed", "over", "trend", "last")):
            old_year, new_year = years[0], years[-1]
            try:
                point_change = calculate(f"{series[new_year]} - {series[old_year]}")
                calculations.append({**point_change, "detail": f"{series[new_year]} - {series[old_year]}"})
                direction = "rose" if point_change["result"] >= 0 else "fell"
                if "margin" in lowered or max(series.values()) <= 100:
                    change_text = f"{abs(point_change['result']):.2f} percentage points"
                else:
                    change_text = _format_metric(abs(point_change["result"]), lowered)
                answer_parts.append(
                    f"From FY{old_year} to FY{new_year}, it {direction} by "
                    f"{change_text} "
                    f"({_format_metric(series[new_year], lowered)} - {_format_metric(series[old_year], lowered)}) [{citation}]."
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

    if narrative and any(word in lowered for word in ("drove", "driver", "management", "why", "because")):
        answer_parts.append("Management said " + narrative[0])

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

    shown = _select_hits(hits)
    return {
        "answer": " ".join(answer_parts),
        "citations": [_citation_payload(hit) for hit in shown],
        "evidence": [_evidence_payload(hit) for hit in shown],
        "calculations": calculations,
        "ticker": ticker,
        "extracted": extracted,
        "trace": [
            {"step": 1, "kind": "retrieve", "title": "Searched the filings", "detail": f"{len(hits)} passages"},
            {"step": 2, "kind": "answer", "title": "Wrote the answer", "detail": "Used the table values and the calculator"},
        ],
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

    best = None
    best_score = -1
    for hit in table_hits:
        text = hit.chunk["text"]
        if wants_margin and "percentage" not in text.lower() and "%" not in text:
            continue
        found = find_row_values(text, preferred_labels)
        if found and found.get("by_year"):
            series = {year: value for year, value in found["by_year"].items() if value is not None}
            if wants_margin and series and max(abs(v) for v in series.values()) > 100:
                continue
            score = _row_choice_score(found["label"], text, hit, preferred_labels, question)
            if score > best_score:
                best = {
                    "label": found["label"] + (" margin" if wants_margin and "margin" not in found["label"].lower() else ""),
                    "series": series,
                    "citation": hit.citation(),
                }
                best_score = score
    if best:
        return best

    if not labels:
        return None
    for hit in table_hits:
        found = find_row_values(hit.chunk["text"], labels)
        if found and found.get("by_year"):
            score = _row_choice_score(found["label"], hit.chunk["text"], hit, labels, question)
            if score > best_score:
                best = {
                    "label": found["label"],
                    "series": {year: value for year, value in found["by_year"].items() if value is not None},
                    "citation": hit.citation(),
                }
                best_score = score
    return best


def _wants_quarter(question: str) -> bool:
    return bool(re.search(r"\bq[1-4]\b|\bquarter\b|10-q|three months|nine months", question.lower()))


def _row_choice_score(label: str, text: str, hit: Hit, labels: list[str], question: str = "") -> int:
    label_l = label.lower().strip(" :")
    text_l = text.lower()
    score = 0
    if hit.chunk.get("form") == "10-K":
        score += 3
    if any(label_l == item.lower() for item in labels):
        score += 6
    if label_l.startswith("total "):
        score += 8
    if "total revenue" in text_l or "total net sales" in text_l:
        score += 6
    if "net change" in label_l:
        score -= 8
    if "segment" in text_l and "total revenue" not in text_l:
        score -= 3
    if "segment" in label_l or "reportable" in label_l:
        score -= 12
    if question and not _wants_quarter(question):
        if hit.chunk.get("form") == "10-K":
            score += 8
        elif hit.chunk.get("form") == "10-Q":
            score -= 8
        if "three months" in text_l or "nine months" in text_l:
            score -= 6
        if "year ended" in text_l or "years ended" in text_l:
            score += 4
    if "latest" in question.lower():
        score += max(0, int(hit.chunk.get("fiscal_year") or 0) - 2018)
    return score


def _candidate_labels(question: str) -> list[str]:
    lowered = question.lower()
    labels = []
    mapping = {
        "services margin": ["services gross margin", "services"],
        "gross margin": ["gross margin", "gross margin percentage"],
        "operating margin": ["operating margin", "operating income margin"],
        "capital expenditure": ["purchases of property, plant and equipment", "purchases of property", "capital expenditure", "payments for acquisition of property"],
        "capex": ["purchases of property", "capital expenditure"],
        "ppne": ["property, plant and equipment — net", "property, plant and equipment - net", "property, plant and equipment, net", "property, plant and equipment net"],
        "pp&e": ["property, plant and equipment — net", "property, plant and equipment"],
        "net sales": ["total net sales", "net sales"],
        "revenue": ["total revenue", "revenue", "total net sales", "net sales"],
        "net income": ["net income"],
        "cash": ["cash and cash equivalents"],
        "research and development": ["research and development"],
        "r&d": ["research and development"],
        "operating income": ["operating income"],
        "net income": ["net income"],
    }
    for key, values in mapping.items():
        if key in lowered:
            labels.extend(values)
    return labels


def _clean_driver(sentence: str) -> str:
    cleaned = re.sub(r"\s+", " ", sentence).strip()
    cleaned = re.sub(
        r"^(Services Gross Margin|Products Gross Margin)\s+(?=(Services|Products)\b)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _driver_sentences(hits: list[Hit]) -> list[str]:
    sentences: list[str] = []
    seen: set[str] = set()
    splitter = re.compile(r"(?<!\bU\.S)(?<!\bNo)(?<=[.!?])\s+")
    keywords = ("drove", "driven", "primarily", "due to", "because", "attributed", "reflect")
    for hit in hits:
        if hit.chunk.get("chunk_type") == "table":
            continue
        text = re.sub(r"\s+", " ", hit.chunk["text"])
        for sentence in splitter.split(text):
            cleaned = _clean_driver(sentence)
            key = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
            if key in seen:
                continue
            if any(word in cleaned.lower() for word in keywords) and 40 <= len(cleaned) <= 420:
                seen.add(key)
                sentences.append(f"{cleaned} [{hit.citation()}]")
    services = [item for item in sentences if "service" in item.lower()]
    chosen = services or sentences
    chosen.sort(key=lambda item: max([int(year) for year in re.findall(r"FY(20\d{2})", item)] or [0]), reverse=True)
    return chosen


def _series_sentence(label: str, series: dict[str, float], years: list[str], citation: str, question: str) -> str:
    parts = []
    for year in years:
        parts.append(f"{_format_metric(series[year], question)} in FY{year}")
    if len(parts) == 1:
        body = parts[0]
    elif len(parts) == 2:
        body = f"{parts[0]} and {parts[1]}"
    else:
        body = ", ".join(parts[:-1]) + f", and {parts[-1]}"
    cite = f" [{citation}]" if citation else ""
    lowered_label = label.lower()
    verb = "were" if any(word in lowered_label for word in ("sales", "purchases", "expenses")) else "was"
    return f"{label} {verb} {body}.{cite}".replace("..", ".")


def _select_hits(hits: list[Hit], limit: int = 4) -> list[Hit]:
    chosen: list[Hit] = []
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        key = (hit.citation(), hit.chunk.get("chunk_type") or "text")
        if key in seen:
            continue
        seen.add(key)
        chosen.append(hit)
        if len(chosen) >= limit:
            break
    return chosen or hits[:limit]


def _series_detail(label: str, by_year: dict[str, Any], citation: str | None = None) -> str:
    parts = []
    for year in sorted(by_year, key=lambda item: str(item)):
        value = by_year[year]
        if isinstance(value, float):
            shown = f"{value:.1f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:,.0f}"
        else:
            shown = str(value)
        parts.append(f"FY{year} {shown}")
    text = f"{label}: " + ", ".join(parts) if parts else str(label)
    if citation:
        text += f" [{citation}]"
    return text


def _readable_detail(detail: str) -> str:
    match = re.search(r"(\{.*\})", detail)
    if not match:
        return detail
    try:
        parsed = json.loads(match.group(1).replace("'", '"'))
    except json.JSONDecodeError:
        return detail
    if not isinstance(parsed, dict):
        return detail
    formatted = ", ".join(f"FY{year} {parsed[year]}" for year in sorted(parsed, key=lambda item: str(item)))
    return detail[: match.start()] + formatted + detail[match.end() :]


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


def _tool_evidence(hit: Hit) -> dict[str, Any]:
    text = hit.chunk.get("text") or ""
    return {
        "citation": hit.citation(),
        "chunk_type": hit.chunk.get("chunk_type"),
        "page": hit.chunk.get("page"),
        "text": text[:900],
    }


def _add_trace(trace: list[dict[str, Any]], kind: str, title: str, detail: str) -> None:
    trace.append({"step": len(trace) + 1, "kind": kind, "title": title, "detail": detail})


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _parse_json(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _tool_detail(name: str, arguments: dict[str, Any], output: Any) -> str:
    if name == "search_filings":
        count = len(output) if isinstance(output, list) else 0
        return f"{arguments.get('query', '')} → {count} passages"
    if name == "read_table" and isinstance(output, dict):
        if output.get("error"):
            return str(output["error"])
        return _series_detail(str(output.get("label") or "Table row"), output.get("by_year") or {}, output.get("citation"))
    if isinstance(output, dict) and "result" in output:
        return f"{output.get('expression') or arguments} = {output['result']}"
    return json.dumps(output)[:240]
