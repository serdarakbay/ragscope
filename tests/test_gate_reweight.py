"""The exploratory reweighting of the calibration set (scripts/gate_reweight.py)."""

import runpy
from pathlib import Path

import pytest

from ragscope.gate.calibrate import threshold_for_risk

mod = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "gate_reweight.py"))
CONF = [0.9, 0.8, 0.7, 0.6]
ERROR = [False, True, False, False]


def test_type_weights_map_the_calibration_mix_to_the_test_mix():
    weights = mod["type_weights"](["a", "a", "t", "t"], ["a", "a", "a", "t"])
    assert weights == {"a": pytest.approx(1.5), "t": pytest.approx(0.5)}


@pytest.mark.parametrize("target", [0.0, 0.25, 0.3, 0.5])
def test_equal_weights_match_the_calibration_rule(target):
    ids = [str(i) for i in range(4)]
    got = mod["weighted_threshold"](CONF, ERROR, [1.0] * 4, target)
    assert got[:2] == threshold_for_risk(CONF, ERROR, ids, target)


def test_a_lighter_error_widens_the_coverage():
    threshold, met, coverage, risk = mod["weighted_threshold"](CONF, ERROR, [1, 0.1, 1, 1], 0.10)
    assert (threshold, met, coverage) == (0.6, True, 1.0)
    assert risk == pytest.approx(0.1 / 3.1)


def test_tied_scores_are_kept_together():
    assert mod["weighted_threshold"]([0.9, 0.9], [False, True], [1, 1], 0.10)[:2] == (0.9, False)
