import numpy as np
import pytest

from ragscope.eval.stats import holm, paired_bootstrap_ci, paired_randomization_test


def test_holm_hand_computed():
    # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone: 0.03, 0.06, 0.06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_caps_at_one():
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_randomization_identical_systems_p_is_one():
    a = np.random.default_rng(0).random(50)
    assert paired_randomization_test(a, a, n_resamples=2000, seed=1) == 1.0


def test_randomization_clear_difference_is_significant():
    b = np.random.default_rng(0).random(50)
    p = paired_randomization_test(b + 0.2, b, n_resamples=2000, seed=1)
    assert p == pytest.approx(1 / 2001)  # no sign flip beats the observed mean


def test_bootstrap_constant_difference():
    b = np.random.default_rng(0).random(40)
    mean, lo, hi = paired_bootstrap_ci(b + 0.1, b, n_resamples=2000, seed=1)
    assert mean == pytest.approx(0.1)
    assert lo == pytest.approx(0.1)
    assert hi == pytest.approx(0.1)


def test_bootstrap_contains_mean_and_is_seeded():
    rng = np.random.default_rng(3)
    a, b = rng.random(100), rng.random(100)
    r1 = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    r2 = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    assert r1 == r2
    mean, lo, hi = r1
    assert lo < mean < hi


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [1.0], n_resamples=10, seed=0)
