"""Do the removed answers hold more errors than chance? (scripts/confirm_gate.py)"""

import runpy
from pathlib import Path

import pytest

mod = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "confirm_gate.py"))


def test_removing_exactly_the_errors_is_the_smallest_p():
    r = mod["removal_test"]([True, True] + [False] * 8, [True, True] + [False] * 8)
    assert r["wrong_removed"] == 2 and r["expected_at_random"] == pytest.approx(0.4)
    assert r["p_raw"] == pytest.approx(1 / 45)  # 1 of C(10, 2) ways


def test_removing_everything_proves_nothing():
    r = mod["removal_test"]([True, False, False], [True, True, True])
    assert r["wrong_removed"] == 1 and r["p_raw"] == pytest.approx(1.0)
