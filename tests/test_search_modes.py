"""scripts/search_modes.py: the rule of docs/EVAL_PROTOCOL.md, section 10."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from search_modes import choose, overlap  # noqa: E402


def row(hit: float, same: float, p95: float) -> dict:
    return {"hybrid_hit@5": hit, "hybrid_overlap@5": same, "p95_ms": p95}


def test_the_first_setting_that_is_good_enough():
    exact = row(0.91, 1.0, 100)
    assert choose({"default": row(0.905, 0.98, 50), "exact": exact}) == "default"
    assert (
        choose({"default": row(0.90, 0.99, 50), "ef": row(0.91, 0.99, 60), "exact": exact}) == "ef"
    )
    assert choose({"default": row(0.91, 0.97, 50), "exact": exact}) == "exact"


def test_exact_search_too_slow():
    rows = {"a": row(0.9, 0.9, 50), "b": row(0.9, 0.95, 60), "exact": row(0.91, 1.0, 400)}
    assert choose(rows) == "b"


def test_overlap():
    assert overlap([["a", "b"], ["c", "x"]], [["b", "a"], ["c", "d"]]) == 0.75
