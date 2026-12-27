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


def test_groups_use_recall_at_five_for_specific_and_twenty_for_broad_questions():
    base = {"corpusids": [7], "query_set": "manual_acl"}
    rows = [base | {"specificity": 1}, base | {"specificity": 0}] * 5
    rows += [r | {"query_set": "inline_acl"} for r in rows]
    late = {str(i): -float(i) for i in range(1, 30)}  # paper 7 is seventh
    groups = script.by_group(rows, [{"7": 1.0}] * 20, [late] * 20)
    assert groups["author_specific"]["old"] == 0 and groups["author_specific"]["new"] == 1
    assert groups["author_broad"]["old"] == groups["author_broad"]["new"] == 1
    assert groups["llm_specific"]["n"] == 5
