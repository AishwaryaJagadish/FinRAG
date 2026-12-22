from finrag.tools import calculate, find_row_values, margin, pct_change


def test_calculate_and_margin():
    assert calculate("((72.4 - 70.1) / 70.1) * 100")["result"] != 0
    assert round(margin(25, 100)["result"], 2) == 25
    assert round(pct_change(100, 110)["result"], 2) == 10
    assert round(calculate("margin(25, 100)")["result"], 2) == 25
    expected = (75.4 / 73.9 * 100) - (73.9 / 71.7 * 100)
    assert round(calculate("margin(75.4, 73.9) - margin(73.9, 71.7)")["result"], 2) == round(expected, 2)


def test_find_row_values():
    table = """
| Line item | 2024 | 2023 | 2022 |
| --- | --- | --- | --- |
| Services | 96,169 | 85,200 | 78,129 |
| Products | 294,866 | 298,085 | 316,199 |
"""
    found = find_row_values(table, ["services"])
    assert found is not None
    assert found["by_year"]["2024"] == 96169

    sparse = """
|  | 2024 | 2023 | 2022 |
| Gross margin percentage: |  |  |  |
| --- | --- | --- | --- |
| Products | 37.2% | 36.5% | 36.3% |
| Services | 73.9% | 70.8% | 71.7% |
"""
    found = find_row_values(sparse, ["services"])
    assert found["by_year"]["2024"] == 73.9

    ppe = """
|  | 2018 | 2017 |
| --- | --- | --- |
| Property, plant and equipment | 24,873 | 24,914 |
| Property, plant and equipment — net | 8,738 | 8,866 |
"""
    found = find_row_values(ppe, ["property, plant and equipment — net", "property, plant and equipment net"])
    assert found["by_year"]["2018"] == 8738

    microsoft = """
| (In millions, except percentages and per share amounts) | 2026 | 2025 | Percentage Change |
| --- | --- | --- | --- |
| Revenue | 331,839 | 281,724 | 18% |
| Net income | 133,749 | 101,832 | 31% |
| As a percent of revenue | 11% | 12% | (1)ppt |
"""
    found = find_row_values(microsoft, ["revenue"])
    assert found["label"] == "Revenue"
    assert found["by_year"]["2026"] == 331839
    assert found["by_year"]["2025"] == 281724

    starred = """
| (Dollars in millions, except per share amounts) | 2018* | 2017 | 2016 | 2015 | 2014 |
| --- | --- | --- | --- | --- | --- |
| Net sales | 32,765 | 31,657 | 30,109 | 30,274 | 31,821 |
"""
    found = find_row_values(starred, ["net sales"])
    assert found["by_year"]["2018"] == 32765
    assert found["by_year"]["2017"] == 31657
