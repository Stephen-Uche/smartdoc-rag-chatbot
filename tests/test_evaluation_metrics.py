import pytest

from evaluation.metrics.answer_metrics import (
    citation_accuracy,
    correctly_refused,
    term_correctness,
)
from evaluation.metrics.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_5():
    retrieved = ["a", "x", "b", "y", "z"]
    assert recall_at_k(retrieved, ["a", "b", "c"], 5) == pytest.approx(2 / 3)


def test_precision_at_5():
    retrieved = ["a", "x", "b", "y", "z"]
    assert precision_at_k(retrieved, ["a", "b"], 5) == pytest.approx(0.4)


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "a"], ["a", "b"]) == 0.5


def test_term_correctness_is_partial():
    answer = "Deep learning uses neural networks."
    assert term_correctness(answer, ["machine learning", "neural networks"]) == 0.5


def test_refusal_detection():
    assert correctly_refused(
        "The information is not available in the documents."
    )


def test_citation_accuracy():
    assert citation_accuracy("Claim [Source 1] [Source 3]", 2) == 0.5