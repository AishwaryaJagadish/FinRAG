from finrag.agent import _parse_json, _public_trace, _read_table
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
    assert titles == ["Plan the filing search", "search_filings", "calculate", "Write the cited answer"]
    assert public[2]["detail"] == "76.2 - 73.9 = 2.3"
