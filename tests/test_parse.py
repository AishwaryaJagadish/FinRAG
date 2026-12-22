from finrag.parse import chunk_filing


HTML = """
<html><body>
<div>Item 7. Management's Discussion and Analysis</div>
<p>Services gross margin increased primarily due to a favorable mix.</p>
<div>Apple Inc. | 2024 Form 10-K | 24</div>
<table>
<tr><th></th><th>2024</th><th>2023</th><th>2022</th></tr>
<tr><td>Services</td><td>73.9%</td><td>70.8%</td><td>71.7%</td></tr>
</table>
<p>(1) Services include advertising and cloud.</p>
</body></html>
"""

META = {
    "ticker": "AAPL",
    "company": "Apple Inc.",
    "form": "10-K",
    "filing_date": "2024-11-01",
    "report_date": "2024-09-28",
    "fiscal_year": 2024,
    "accession": "x",
    "source_url": "http://example",
}


def test_parser_skips_tags_with_missing_attributes():
    html = """
    <html><body>
    <div style="display:none">secret</div>
    <p>Revenue was 100.</p>
    <table>
    <tr><th></th><th>2025</th></tr>
    <tr><td>Revenue</td><td>100</td></tr>
    </table>
    </body></html>
    """
    chunks = chunk_filing(html, META)
    assert chunks
    assert all("secret" not in chunk.text for chunk in chunks)


def test_table_chunk_keeps_footnote_and_page():
    chunks = chunk_filing(HTML, META)
    tables = [chunk for chunk in chunks if chunk.chunk_type == "table"]
    assert tables
    table = tables[0]
    assert table.page == 24
    assert "Services" in table.text
    assert "Footnotes" in table.text
    assert "73.9%" in table.text
