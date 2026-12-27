"""The pure parts of scripts/explore_search.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import explore_search as script  # noqa: E402


def test_ranks_count_from_one_and_zero_means_missing():
    runs = [{"a": 3.0, "b": 2.0}, {"b": 1.0}]
    assert script.ranks(["b", "a"], runs) == [2, 0]


def test_a_reranker_that_moves_papers_into_the_top_five_helps():
    places = {"none": [6] * 30 + [1] * 10, "good": [1] * 40, "same": [6] * 30 + [1] * 10}
    out = script.rerank_result(places)
    assert out["good"]["hit@5"]["old"] == 0.25 and out["good"]["hit@5"]["new"] == 1.0
    assert out["good"]["hit@5"]["difference"]["ci_low"] > 0
    assert out["good"]["hit@5"]["p_holm"] == 2 * out["good"]["hit@5"]["p"]
    assert out["same"]["mrr@10"]["difference"]["mean"] == 0
