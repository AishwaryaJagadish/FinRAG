from finrag.agent import _clean_driver, _parse_json, _public_trace, _read_table, _series_sentence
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
