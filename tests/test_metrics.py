import pytest

from ragscope.eval.metrics import METRICS, evaluate

QRELS = {"q1": {"d1": 1}, "q2": {"d2": 1, "d3": 1}, "q3": {"d4": 1}}


def test_metric_names():
    assert METRICS == ["nDCG@10", "R@5", "R@10", "R@100", "MRR@10"]


def test_perfect_and_partial_runs():
    run = {
        "q1": {"d1": 3.0, "x": 2.0},  # relevant at rank 1
        "q2": {"x": 3.0, "d2": 2.0},  # one of two relevant, at rank 2
    }
    per_query = evaluate(QRELS, run)
    assert per_query["nDCG@10"]["q1"] == pytest.approx(1.0)
    assert per_query["MRR@10"]["q2"] == pytest.approx(0.5)
    assert per_query["R@5"]["q2"] == pytest.approx(0.5)


def test_query_missing_from_run_scores_zero():
    per_query = evaluate(QRELS, {"q1": {"d1": 1.0}})
    for name in METRICS:
        assert set(per_query[name]) == {"q1", "q2", "q3"}
        assert per_query[name]["q3"] == 0.0
