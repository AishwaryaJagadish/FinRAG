from finrag.retrieve import HybridIndex, expand_query


def test_bm25_and_tfidf_still_search_without_question_rules():
    index = HybridIndex()
    index.build(
        [
            {
                "id": "a",
                "ticker": "AAPL",
                "company": "Apple",
                "form": "10-K",
                "fiscal_year": 2024,
                "section": "Item 7",
                "page": 26,
                "chunk_type": "table",
                "text": "Services gross margin percentage 73.9 70.8 71.7",
            },
            {
                "id": "b",
                "ticker": "AAPL",
                "company": "Apple",
                "form": "10-K",
                "fiscal_year": 2024,
                "section": "Item 1",
                "page": 4,
                "chunk_type": "text",
                "text": "The company designs smartphones and computers.",
            },
        ]
    )
    keyword = index.search("services margin", ticker="AAPL", strategy="keyword", top_k=1)
    dense = index.search("services margin", ticker="AAPL", strategy="dense", top_k=1)
    assert keyword[0].chunk["id"] == "a"
    assert dense[0].chunk["id"] == "a"
    assert expand_query("services margin") == "services margin"
