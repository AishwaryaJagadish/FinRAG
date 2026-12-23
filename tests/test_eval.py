from finrag.eval import _contains_gold, sample_questions


def test_strict_gold_requires_every_number():
    assert _contains_gold("Services margin was 73.90, 75.40, and 76.20.", "73.90 75.40 76.20")
    assert not _contains_gold("Services margin was 73.90.", "73.90 75.40 76.20")
    assert _contains_gold("Capex was $1,577 million.", "$1577.00")


def test_sample_questions_are_stable_and_spread():
    first = sample_questions(limit=10, seed=13)
    second = sample_questions(limit=10, seed=13)
    assert [row["financebench_id"] for row in first] == [row["financebench_id"] for row in second]
    assert len({row["company"] for row in first}) >= 5
    assert len({row["question_type"] for row in first}) >= 2
