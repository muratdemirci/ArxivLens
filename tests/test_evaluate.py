"""Tests for evaluation metrics (pure functions, no model/index needed)."""

from arxivlens.evaluate import (
    reciprocal_rank,
    recall_at_k,
    ranked_paper_ids,
    has_citation,
)


def test_reciprocal_rank_first_position():
    assert reciprocal_rank("a", ["a", "b", "c"]) == 1.0


def test_reciprocal_rank_third_position():
    assert reciprocal_rank("c", ["a", "b", "c"]) == 1 / 3


def test_reciprocal_rank_absent():
    assert reciprocal_rank("z", ["a", "b", "c"]) == 0.0


def test_recall_at_k_hit():
    assert recall_at_k("b", ["a", "b", "c"], k=2) is True


def test_recall_at_k_miss_outside_k():
    assert recall_at_k("c", ["a", "b", "c"], k=2) is False


def test_ranked_paper_ids_dedupes_preserving_order():
    hits = [
        {"meta": {"arxiv_id": "1"}},
        {"meta": {"arxiv_id": "1"}},
        {"meta": {"arxiv_id": "2"}},
    ]
    assert ranked_paper_ids(hits) == ["1", "2"]


def test_has_citation_true():
    assert has_citation("This is supported [Some Paper].") is True


def test_has_citation_false():
    assert has_citation("No citation here.") is False
