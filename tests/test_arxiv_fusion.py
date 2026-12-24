"""Choice of the arXiv first-stage setting (scripts/arxiv_fusion.py)."""

import runpy
from pathlib import Path

import pytest

from ragscope.config import RetrievalConfig

mod = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "arxiv_fusion.py"))


def test_summary_counts_ranks():
    s = mod["summarize"]({"a": [1, 5, 6, None]})["a"]
    assert s["hit@5"] == 0.5 and s["mrr@10"] == pytest.approx((1 + 1 / 5 + 1 / 6) / 4)


def test_choice_uses_hits_then_mrr_then_distance_to_current():
    base = RetrievalConfig(method="hybrid", dense_model="m", fusion="weighted", dense_weight=0.7)
    names = list(mod["settings"](base))
    assert names[0] == "weighted_0.7" and set(names) >= {"rrf", "dense", "bm25", "weighted_0.1"}
    flat = {n: {"hit@5": 0.8, "mrr@10": 0.5} for n in names}
    assert mod["choose"](flat) == "weighted_0.7"
    assert mod["choose"](flat | {"rrf": {"hit@5": 0.8, "mrr@10": 0.6}}) == "rrf"
    assert mod["choose"](flat | {"bm25": {"hit@5": 0.9, "mrr@10": 0.1}}) == "bm25"
