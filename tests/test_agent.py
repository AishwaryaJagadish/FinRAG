from finrag.agent import (
    _citation_check,
    _clean_driver,
    _compose_answer,
    _parse_json,
    _public_trace,
    _read_table,
    _row_choice_score,
    _select_hits,
    _series_sentence,
    answer_question,
)
from finrag.retrieve import Hit


def test_parse_planner_json():
    parsed = _parse_json('{"ticker":"AAPL","searches":["services margin"],"table_labels":["Services"]}')
    assert parsed["ticker"] == "AAPL"
    fenced = _parse_json('```json\n{"goal":"cite the margin"}\n```')
    assert fenced["goal"] == "cite the margin"


def test_read_table_returns_year_values():
    hit = Hit(
        chunk={
            "id": "t1",
            "ticker": "AAPL",
            "form": "10-K",
            "fiscal_year": 2024,
            "section": "Item 7",
            "page": 26,
            "chunk_type": "table",
            "text": """
|  | 2024 | 2023 | 2022 |
| --- | --- | --- | --- |
| Services | 73.9% | 70.8% | 71.7% |
""",
        },
        score=1.0,
    )
    found = _read_table(["Services"], [hit])
    assert found is not None
    assert found["by_year"]["2024"] == 73.9
    assert "p.26" in found["citation"]


def test_public_trace_hides_failed_calculator_calls():
    trace = [
        {"step": 1, "kind": "plan", "title": "Plan the filing search", "detail": "Check the margin"},
        {"step": 2, "kind": "tool", "title": "search_filings", "detail": "services margin → 8 passages"},
        {
            "step": 3,
            "kind": "tool",
            "title": "calculate",
            "detail": '{"error": "Could not calculate \'margin(75.4, 75.4 - 73.9)\': invalid syntax."}',
        },
        {"step": 4, "kind": "tool", "title": "percent_change", "detail": "((75.4) - (73.9)) / (73.9) * 100 = 2.0298"},
        {"step": 5, "kind": "tool", "title": "calculate", "detail": "76.2 - 73.9 = 2.3"},
        {"step": 6, "kind": "answer", "title": "Write the cited answer", "detail": "Services margin rose."},
    ]
    public = _public_trace(trace)
    titles = [item["title"] for item in public]
    assert titles == ["Planned the search", "Searched the filings", "Did the math", "Wrote the answer"]
    assert public[2]["detail"] == "76.2 - 73.9 = 2.3"


def test_public_trace_reads_table_values_without_python_dicts():
    public = _public_trace(
        [
            {
                "step": 1,
                "kind": "tool",
                "title": "read_table",
                "detail": "Services: {'2026': 76.2, '2025': 75.4, '2024': 73.9} [AAPL 10-K FY2026 Item 7 p.26]",
            }
        ]
    )
    assert public[0]["title"] == "Read the table"
    assert "{'2026'" not in public[0]["detail"]
    assert "FY2024 73.9" in public[0]["detail"]
    assert "FY2026 76.2" in public[0]["detail"]


def test_clean_driver_drops_repeated_heading():
    sentence = _clean_driver("Services Gross Margin Services gross margin increased during 2026 compared to 2025 primarily due to higher Services net sales.")
    assert sentence.startswith("Services gross margin increased")
    assert "Services Gross Margin Services" not in sentence
    kept = _clean_driver("Services gross margin percentage increased during 2026 compared to 2025 primarily due to a different mix of services.")
    assert kept.startswith("Services gross margin percentage increased")


def test_series_sentence_reads_like_a_plain_answer():
    text = _series_sentence(
        "Services margin",
        {"2024": 73.9, "2025": 75.4, "2026": 76.2},
        ["2024", "2025", "2026"],
        "AAPL 10-K FY2026 Item 7 p.26",
        "margin",
    )
    assert text.startswith("Services margin was")
    assert "73.90% in FY2024" in text
    assert "76.20% in FY2026" in text
    assert "FY2024 =" not in text


def test_annual_10k_beats_quarterly_table():
    annual = Hit(
        chunk={
            "id": "k",
            "ticker": "MSFT",
            "form": "10-K",
            "fiscal_year": 2026,
            "section": "Item 7",
            "page": 39,
            "chunk_type": "table",
            "text": "| Research and development | 35,562 | 32,488 |",
        },
        score=1.0,
    )
    quarterly = Hit(
        chunk={
            "id": "q",
            "ticker": "MSFT",
            "form": "10-Q",
            "fiscal_year": 2026,
            "section": "Item 1",
            "page": 2,
            "chunk_type": "table",
            "text": "| Total revenue | 92,279 |\n| Research and development | 9,047 |",
        },
        score=1.0,
    )
    question = "What was Microsoft's research and development expense in FY2026?"
    annual_score = _row_choice_score("Research and development", annual.chunk["text"], annual, ["research and development"], question)
    quarterly_score = _row_choice_score("Research and development", quarterly.chunk["text"], quarterly, ["research and development"], question)
    assert annual_score > quarterly_score


def test_consolidated_net_sales_beats_segment_total():
    consolidated = Hit(
        chunk={
            "id": "c",
            "ticker": "MMM",
            "form": "10-K",
            "fiscal_year": 2025,
            "section": "Item 8",
            "page": 39,
            "chunk_type": "table",
            "text": "| Years ended December 31, | 2025 | 2024 | 2023 |\n| Net sales | 24,948 | 24,575 | 24,610 |",
        },
        score=1.0,
    )
    segment = Hit(
        chunk={
            "id": "s",
            "ticker": "MMM",
            "form": "10-K",
            "fiscal_year": 2025,
            "section": "Item 8",
            "page": 100,
            "chunk_type": "table",
            "text": "| Total reportable business segment net sales | 24,576 |",
        },
        score=1.0,
    )
    question = "What was 3M's total net sales in the latest 10-K?"
    labels = ["total net sales", "net sales"]
    consolidated_score = _row_choice_score("Net sales", consolidated.chunk["text"], consolidated, labels, question)
    segment_score = _row_choice_score(
        "Total reportable business segment net sales",
        segment.chunk["text"],
        segment,
        labels,
        question,
    )
    assert consolidated_score > segment_score


def _sample_hit():
    return Hit(
        chunk={
            "id": "t1",
            "ticker": "AAPL",
            "form": "10-K",
            "fiscal_year": 2026,
            "section": "Item 7",
            "page": 26,
            "chunk_type": "table",
            "text": "| Services | 76.2% | 75.4% | 73.9% |",
            "source_url": "http://example",
        },
        score=1.0,
    )


def test_agent_keeps_the_llm_answer(monkeypatch):
    from finrag import agent as agent_mod

    hit = _sample_hit()
    monkeypatch.setattr(agent_mod, "provider_status", lambda: {"provider": "ollama", "model": "llama3.1", "ready": True, "agent": True})
    monkeypatch.setattr(agent_mod.INDEX, "search", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(agent_mod.INDEX, "indexed_tickers", lambda: ["AAPL"])
    monkeypatch.setattr(
        agent_mod,
        "_plan",
        lambda question, ticker: {
            "ticker": "AAPL",
            "goal": question,
            "searches": [question],
            "table_labels": ["Services"],
            "needs_calculation": False,
        },
    )
    monkeypatch.setattr(
        agent_mod,
        "chat",
        lambda messages, tools=None, json_mode=False: {
            "content": "The model wrote this cited answer [AAPL 10-K FY2026 Item 7 p.26].",
            "tool_calls": [],
        },
    )
    monkeypatch.setattr(agent_mod, "_compose_answer", lambda question, grounded: "COMPOSED RULE ANSWER")

    result = answer_question("How did Apple's services margin change?", ticker="AAPL")
    assert result["mode"] == "llm"
    assert result["failed"] is False
    assert result["answer"].startswith("The model wrote this cited answer")
    assert "COMPOSED RULE ANSWER" not in result["answer"]


def test_llm_failure_is_not_counted_as_an_llm_answer(monkeypatch):
    from finrag import agent as agent_mod

    monkeypatch.setattr(agent_mod, "provider_status", lambda: {"provider": "ollama", "model": "llama3.1", "ready": True, "agent": True})
    monkeypatch.setattr(agent_mod, "_agent_answer", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("ollama down")))

    result = answer_question("What was Apple net sales?", ticker="AAPL", allow_fallback=False)
    assert result["mode"] == "llm"
    assert result["failed"] is True
    assert result["answer"] == ""
    assert "ollama down" in result["error"]


def test_no_llm_mode_is_labeled(monkeypatch):
    from finrag import agent as agent_mod

    hit = _sample_hit()
    monkeypatch.setattr(agent_mod, "provider_status", lambda: {"provider": "local", "model": "extractive-calculator", "ready": True, "agent": False})
    monkeypatch.setattr(agent_mod.INDEX, "search", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(agent_mod.INDEX, "chunks", [hit.chunk])

    result = answer_question("How did Apple's services margin change?", ticker="AAPL")
    assert result["mode"] == "no-LLM"
    assert result["failed"] is False
    assert result["answer"]


def test_question_rules_are_off_by_default():
    from finrag.agent import _candidate_labels
    from finrag.retrieve import expand_query

    assert expand_query("What is the quick ratio?") == "What is the quick ratio?"
    assert expand_query("3M FY2018 net PPNE") == "3M FY2018 net PPNE"
    assert _candidate_labels("How did Apple's services margin change?") == []
    assert _candidate_labels("What is the year end FY2018 net PPNE for 3M?") == []


def test_question_rules_can_be_turned_on(monkeypatch):
    import finrag.agent as agent_mod
    import finrag.retrieve as retrieve_mod

    monkeypatch.setattr(retrieve_mod, "QUESTION_RULES", True)
    monkeypatch.setattr(agent_mod, "QUESTION_RULES", True)
    assert "inventories" in retrieve_mod.expand_query("What is the quick ratio?")
    assert "property plant and equipment" in retrieve_mod.expand_query("3M FY2018 net PPNE")
    assert "services" in agent_mod._candidate_labels("How did Apple's services margin change?")
    assert any("property, plant and equipment" in label for label in agent_mod._candidate_labels("net PPNE"))


def test_first_source_is_the_page_the_answer_cites():
    first = Hit(
        chunk={"id": "a", "ticker": "AAPL", "form": "10-K", "fiscal_year": 2026, "section": "Item 8", "page": 31, "chunk_type": "table", "text": "Net sales"},
        score=1.0,
    )
    cited = Hit(
        chunk={"id": "b", "ticker": "AAPL", "form": "10-K", "fiscal_year": 2026, "section": "Item 7", "page": 26, "chunk_type": "table", "text": "Services margin"},
        score=0.5,
    )
    shown = _select_hits([first, cited], answer="Services margin was 76.20% [AAPL 10-K FY2026 Item 7 p.26].")
    assert shown[0].chunk["page"] == 26
    check = _citation_check("Services margin was 76.20% [AAPL 10-K FY2026 Item 7 p.26].", [first, cited])
    assert check["ok"] is True
    flagged = _citation_check("The figure is on p.99.", [first, cited])
    assert flagged["ok"] is False
    assert "p.99" in flagged["flag"]


def test_compose_answer_stays_available_for_no_llm():
    text = _compose_answer(
        "How did Apple's services margin change over the last three years?",
        {
            "series": {
                "label": "Services",
                "by_year": {"2024": 73.9, "2025": 75.4, "2026": 76.2},
                "citation": "AAPL 10-K FY2026 Item 7 p.26",
            }
        },
    )
    assert "73.90%" in text
    assert "p.26" in text
