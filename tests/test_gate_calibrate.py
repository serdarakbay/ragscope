import numpy as np

from ragscope.gate.calibrate import (
    Standardizer,
    aurc,
    cv_aurc_logistic,
    fit_logistic,
    risk_coverage,
    threshold_for_risk,
)


def test_risk_coverage_hand_example():
    conf = [0.9, 0.8, 0.7, 0.6]
    error = [False, True, False, True]
    ids = ["a", "b", "c", "d"]
    cov, risk = risk_coverage(conf, error, ids)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(risk, [0, 0.5, 1 / 3, 0.5])
    assert aurc(conf, error, ids) == np.mean(risk)


def test_ties_break_by_id():
    a = aurc([0.5, 0.5, 0.9], [True, False, False], ["x", "y", "z"])
    b = aurc([0.5, 0.9, 0.5], [False, False, True], ["y", "z", "x"])
    assert a == b


def test_constant_signal_aurc_equals_base_error_rate():
    ids = ["answerable-1", "answerable-2", "trap-1", "unindexed-1"]
    error = [False, False, True, True]
    assert aurc([0.5] * 4, error, ids) == np.mean(error)


def test_threshold_widest_prefix_under_target():
    conf = [1.0 - 0.05 * i for i in range(10)]
    # errors at items 8, 9 -> risk at 7 prefix = 0, at 8 = 1/8 > .10 -> widest ok = 7
    error = [False] * 7 + [True, True, True]
    ids = [f"q{i}" for i in range(10)]
    thr, met = threshold_for_risk(conf, error, ids, 0.10)
    assert met is True
    assert thr == conf[6]
    thr, met = threshold_for_risk(conf, [True] * 10, ids, 0.10)
    assert met is False


def test_threshold_unmet_takes_lowest_risk_prefix():
    thr, met = threshold_for_risk([0.9, 0.8, 0.7], [True, False, False], ["a", "b", "c"], 0.0)
    assert met is False
    assert thr == 0.7  # risk 1, .5, 1/3 -> lowest at full prefix


def test_logistic_separates():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    w, b = fit_logistic(X, y)
    s = Standardizer.fit(X)
    z = s.transform(X) @ w + b
    assert np.array_equal(np.argsort(z), np.arange(6))
    assert z[0] < 0 < z[-1]
    fit_logistic(np.ones((6, 1)), y)  # constant column: no raise


def test_standardizer_zero_std_is_one():
    s = Standardizer.fit(np.array([[1.0, 2.0], [1.0, 4.0]]))
    assert s.std[0] == 1.0


def test_cv_aurc_deterministic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    error = X[:, 0] + rng.normal(scale=0.5, size=60) > 0
    ids = [f"q{i}" for i in range(60)]
    assert cv_aurc_logistic(X, error, ids) == cv_aurc_logistic(X, error, ids)


def test_threshold_never_splits_tie_group():
    conf, error, ids = [0.9, 0.9, 0.9], [False, False, True], ["a", "b", "c"]
    # prefix of 2 would split the tie group; only the full prefix (risk 1/3) is valid
    assert threshold_for_risk(conf, error, ids, 0.5) == (0.9, True)
    assert threshold_for_risk(conf, error, ids, 0.2) == (0.9, False)
    # tie group at the cut is skipped in favour of the earlier boundary
    conf, error, ids = [0.9, 0.8, 0.8], [False, False, True], ["a", "b", "c"]
    assert threshold_for_risk(conf, error, ids, 0.2) == (0.9, True)


def test_standardizer_constant_non_dyadic_column():
    s = Standardizer.fit(np.column_stack([np.full(7, 0.7), np.arange(7.0)]))
    assert s.std[0] == 1.0


def test_threshold_counts_a_tied_prefix_whose_risk_is_exactly_the_target():
    conf = [1.0] + [0.5] * 9
    error = [False] * 9 + [True]  # 1 error in 10 items: risk 0.1
    assert threshold_for_risk(conf, error, list("abcdefghij"), 0.10) == (0.5, True)
