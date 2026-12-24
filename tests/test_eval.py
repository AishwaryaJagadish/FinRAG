from finrag.config import DEMO_EVAL
from finrag.eval import (
    _contains_gold,
    _document_not_supported,
    _retrieval_matches_evidence,
    load_questions,
    run_demo_eval,
    sample_questions,
)


def test_strict_gold_requires_every_number():
    assert _contains_gold("Services margin was 73.90, 75.40, and 76.20.", "73.90 75.40 76.20")
    assert not _contains_gold("Services margin was 73.90.", "73.90 75.40 76.20")
    assert _contains_gold("Capex was $1,577 million.", "$1577.00")


def test_gold_scorer_handles_negatives_years_and_rounding():
    gold = "No, American Water Works had negative working capital of -$1561M in FY 2022."
    assert _contains_gold(gold, gold)
    assert _contains_gold("Working capital was -$1,561 million.", gold)
    assert _contains_gold("The deficit was -1561.", gold)
    assert not _contains_gold("Working capital was 1561 million.", gold)
    assert _contains_gold("DPO was 63.9 days.", "63.86")
    assert _contains_gold("Microsoft decreased its debt by $2.5bn.", "No. Microsoft decreased its debt by $2.5bn in FY 2023 vs FY 2022.")
    amcor = (
        "Amcor Finance (USA), Inc. and Amcor Flexibles North America, Inc., entered into supplemental "
        "indentures relating to Guaranteed Senior Notes due 2026 and 2028."
    )
    assert not _contains_gold("The filing may be related to the South Africa fire and Amcor Finance.", amcor)


def test_every_gold_answer_passes_its_own_scorer():
    failed = [
        row["financebench_id"]
        for row in load_questions()
        if not _contains_gold(row["answer"], row["answer"])
    ]
    assert failed == []


def test_retrieval_scores_financebench_evidence_not_the_final_number():
    evidence = ["One customer accounted for 16% of our consolidated net revenue for the year ended December 31, 2022."]
    assert _retrieval_matches_evidence(
        "One customer accounted for 16% of our consolidated net revenue for the year ended December 31, 2022. Sales to this customer...",
        evidence,
    )
    assert not _retrieval_matches_evidence("The calculated answer is 6.25.", ["Cost of products sold 11,897 Inventories 2,289"])


def test_eight_k_and_earnings_are_document_not_supported():
    assert _document_not_supported({"doc_name": "AMCOR_2022_8K_dated-2022-07-01"})
    assert _document_not_supported({"doc_name": "MGMRESORTS_2022Q4_EARNINGS"})
    assert not _document_not_supported({"doc_name": "AMERICANWATERWORKS_2022_10K"})


def test_sample_questions_are_stable_and_spread():
    first = sample_questions(limit=10, seed=13)
    second = sample_questions(limit=10, seed=13)
    assert [row["financebench_id"] for row in first] == [row["financebench_id"] for row in second]
    assert len({row["company"] for row in first}) >= 5
    assert len({row["question_type"] for row in first}) >= 2
    unsupported = [row["company"] for row in first if _document_not_supported(row)]
    assert set(unsupported) == {"Amcor", "MGM Resorts"}


def test_demo_eval_with_question_rules_on(monkeypatch):
    import finrag.agent as agent_mod
    import finrag.retrieve as retrieve_mod

    monkeypatch.setattr(retrieve_mod, "QUESTION_RULES", True)
    monkeypatch.setattr(agent_mod, "QUESTION_RULES", True)
    monkeypatch.setattr(retrieve_mod, "embeddings_available", lambda: False)
    monkeypatch.setattr(retrieve_mod, "reranker_available", lambda: False)
    original = DEMO_EVAL.read_text() if DEMO_EVAL.exists() else None
    try:
        summary = run_demo_eval()
        assert summary["n"] == 12
        assert summary["finrag"] == 1.0
        assert all(row["finrag_hit"] for row in summary["results"])
    finally:
        if original is not None:
            DEMO_EVAL.write_text(original)
