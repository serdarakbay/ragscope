"""scripts/source_check.py: what counts as right, and the rule."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "source_check.py"
spec = importlib.util.spec_from_file_location("source_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def row(kind="answerable", cited=("a",), refused_now=False, abstained=False, flagged=False) -> dict:
    return {
        "type": kind,
        "gold": "a" if kind == "answerable" else None,
        "cited": list(cited),
        "abstained": abstained,
        "flagged": flagged,
        "refused_now": refused_now,
    }


def test_outcomes():
    assert check.outcome(row()) == "right" and check.outcome(row(cited=["b"])) == "different"
    assert check.outcome(row("unindexed")) == "different"
    assert check.outcome(row("unindexed", flagged=True)) == check.outcome(row("trap")) == "other"
    assert check.outcome(row(abstained=True)) == check.outcome(row(cited=[])) == "none"


def test_rule_needs_half_removed_and_few_lost():
    right = [row(refused_now=n < 3) for n in range(100)]
    different = [row(cited=["b"], refused_now=n < 5) for n in range(10)]
    s = check.summarize(right + different)
    assert (s["removed_different"], s["lost_right"], s["meets_rule"]) == (5, 3, True)
    assert not check.summarize([*right, row(refused_now=True), *different])["meets_rule"]
    assert not check.summarize(right + different[1:] + [row(cited=["b"])] * 2)["meets_rule"]
