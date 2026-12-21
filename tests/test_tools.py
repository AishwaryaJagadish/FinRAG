from finrag.tools import calculate, find_row_values, margin, pct_change


def test_calculate_and_margin():
    assert calculate("((72.4 - 70.1) / 70.1) * 100")["result"] != 0
    assert round(margin(25, 100)["result"], 2) == 25
    assert round(pct_change(100, 110)["result"], 2) == 10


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
