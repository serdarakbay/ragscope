"""scripts/source_check.py: the three signals and the rule."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "source_check.py"
spec = importlib.util.spec_from_file_location("source_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def row(kind="answerable", cited=("a",), **fields) -> dict:
    base = {"type": kind, "gold": "a" if kind == "answerable" else None, "cited": list(cited)}
    return base | {"abstained": False, "flagged": False} | fields


def test_outcomes():
    assert check.outcome(row()) == "right" and check.outcome(row(cited=["b"])) == "different"
    assert check.outcome(row("unindexed")) == "different"
    assert check.outcome(row("unindexed", flagged=True)) == check.outcome(row("trap")) == "other"
    assert check.outcome(row(abstained=True)) == check.outcome(row(cited=[])) == "none"


def test_every_cited_paper_must_fail():
    assert check.warns({"check": {"a": "No.", "b": "no"}}, "check", None)
    assert not check.warns({"check": {"a": "No.", "b": "Yes"}}, "check", None)
    miss, fine = "GNN | present\nlogs | Missing", "GNN | present"
    assert check.warns({"details": {"a": miss}}, "details", None)
    assert not check.warns({"details": {"a": miss, "b": fine}}, "details", None)
    assert not check.warns({"details": {"a": "I cannot say."}}, "details", None)
    assert check.warns({"reranker": 0.1}, "reranker", 0.2)


def test_cut_leaves_at_most_three_percent_below():
    right = [float(n) for n in range(278)]
    assert sum(r < check.cut_for(right) for r in right) == 8


def test_rule_and_winner():
    right = [row(reranker=1.0, check={"a": "no" if n < 3 else "yes"}) for n in range(100)]
    different = [
        row(cited=["b"], reranker=0.0 if n < 6 else 2.0, check={"b": "no" if n < 5 else "yes"})
        for n in range(10)
    ]
    grades = {
        "check": check.grade(right + different, "check"),
        "reranker": check.grade(right + different, "reranker", 0.5),
    }
    assert grades["check"]["warned_different"] == [5, 10] and grades["check"]["passes"]
    assert grades["check"]["p"] < 0.05
    assert check.winner(grades) == "reranker"
    worse = [*right, row(reranker=1.0, check={"a": "no"})]
    assert not check.grade(worse + different, "check")["passes"]
    assert check.winner({"check": check.grade(worse + different, "check")}) is None


def test_worse_than_random_signal_is_not_significant():
    right = [row(details={"a": "x | Missing" if n < 80 else "ok"}) for n in range(100)]
    different = [
        row(cited=["b"], details={"b": "x | Missing" if n < 5 else "ok"}) for n in range(10)
    ]
    g = check.grade(right + different, "details")
    assert g["p"] > 0.5
