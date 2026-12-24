"""Stratified claim sampling and the weighted agreement estimates."""

import random

import pytest

from ragscope.eval.sampling import draw, is_hard, weighted_agreement


def _claim(judge=True, nli=0.9):
    return {"judge": judge, "nli": nli}


@pytest.mark.parametrize(
    ("claim", "other", "hard"),
    [
        (_claim(), None, False),
        (_claim(), True, False),
        (_claim(judge=False), None, True),
        (_claim(nli=0.2), None, True),
        (_claim(nli=None), None, False),
        (_claim(), False, True),
    ],
)
def test_is_hard(claim, other, hard):
    assert is_hard(claim, other) is hard


def test_draw_takes_hard_first_and_fills_with_easy():
    claims = [{"i": i} for i in range(100)]
    hard = [i < 7 for i in range(100)]
    sample, population = draw(claims, hard, 20, 25, random.Random(1))
    assert population == {"hard": 7, "easy": 93}
    assert [s for s, _ in sample] == ["hard"] * 7 + ["easy"] * 13
    assert len({c["i"] for _, c in sample}) == 20
    capped, _ = draw(claims, hard, 20, 5, random.Random(1))
    assert [s for s, _ in capped].count("hard") == 5 and len(capped) == 20


def test_weights_undo_the_oversampling():
    """10 hard claims, all wrong, all sampled; 90 easy ones, 9 sampled, all right."""
    rows = [("hard", True, False)] * 10 + [("easy", True, True)] * 9
    r = weighted_agreement(rows, {"hard": 10, "easy": 90})
    assert r["agreement"] == pytest.approx(0.9)  # not 9 / 19
    assert r["b_no_when_a_yes"] == pytest.approx(0.1)
    assert r["b_yes_when_a_no"] is None  # a never said no
    assert r["strata"]["easy"]["disagree"] == 0
    assert r["strata"]["easy"]["ci_high"] == pytest.approx(0.3363, abs=1e-4)  # 1 - 0.025 ** (1/9)


def test_full_sample_gives_plain_kappa():
    rows = [("easy", True, True)] * 2 + [("hard", False, False), ("hard", False, True)]
    r = weighted_agreement(rows, {"hard": 2, "easy": 2})
    assert r["kappa"] == pytest.approx(0.5) and r["agreement"] == pytest.approx(0.75)


def test_unsampled_stratum_gives_no_weighted_numbers():
    r = weighted_agreement([("hard", False, False)], {"hard": 1, "easy": 50})
    assert r["agreement"] is None and r["kappa"] is None and r["strata"]["easy"]["n"] == 0
