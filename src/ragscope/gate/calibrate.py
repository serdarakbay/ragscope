"""Calibration math for the evidence gate: risk-coverage, AURC, threshold, logistic fit.

Higher confidence = the gate is more willing to answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def _order(conf: Sequence[float], ids: Sequence[str]) -> np.ndarray:
    """Indices sorted by confidence desc, then id asc (stable, reproducible)."""
    return np.array(sorted(range(len(conf)), key=lambda i: (-conf[i], ids[i])), dtype=int)


def risk_coverage(
    conf: Sequence[float], error: Sequence[bool], ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and risk at each prefix of the confidence-sorted items (tie-group averaged)."""
    n = len(conf)
    order = _order(conf, ids)
    err = np.asarray(error, dtype=float)[order]
    sorted_conf = np.asarray(conf, dtype=float)[order]
    # Average error within each confidence tie group so arbitrary id ordering cannot bias AURC.
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_conf[end] == sorted_conf[start]:
            end += 1
        if end - start > 1:
            err[start:end] = err[start:end].mean()
        start = end
    count = np.arange(1, n + 1)
    return count / n, np.cumsum(err) / count


def aurc(conf: Sequence[float], error: Sequence[bool], ids: Sequence[str]) -> float:
    """Mean risk over the n prefix points."""
    return float(np.mean(risk_coverage(conf, error, ids)[1]))


def threshold_for_risk(
    conf: Sequence[float],
    error: Sequence[bool],
    ids: Sequence[str],
    target: float = 0.10,
) -> tuple[float, bool]:
    """Confidence of the last item of the widest prefix with risk <= target.

    Returns (threshold, target_met). If no prefix meets the target, uses the
    lowest-risk prefix (widest on ties) and returns target_met False. Prefixes
    end only at tie-group boundaries.
    """
    order = _order(conf, ids)
    sorted_conf = np.asarray(conf, dtype=float)[order]
    # Whole error counts, not the tie averages of `risk_coverage`: their float error can push a
    # prefix with exactly the target risk over it. At a tie-group boundary both are the same risk.
    risk = np.cumsum(np.asarray(error, dtype=float)[order]) / np.arange(1, len(conf) + 1)
    # `score >= threshold` passes whole tie groups, so a prefix may only end
    # where the next confidence differs (or at the last item).
    valid = np.append(sorted_conf[:-1] != sorted_conf[1:], True)
    ok = np.flatnonzero(valid & (risk <= target))
    if len(ok):
        return float(sorted_conf[ok[-1]]), True
    cand = np.flatnonzero(valid)
    best = cand[risk[cand] == risk[cand].min()][-1]
    return float(sorted_conf[best]), False


@dataclass(frozen=True)
class Standardizer:
    """z = (x - mean) / std per column; a (near-)zero-variance column gets std 1.0."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Standardizer:
        std = X.std(axis=0)
        return cls(X.mean(axis=0), np.where(std < 1e-12, 1.0, std))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    """L2 logistic regression; y = 1 means "should answer".

    Convention: weights and bias are in standardised space. X is standardised
    internally with Standardizer.fit(X); score a row as
    sigmoid(w . ((x - mean) / std) + b), taking mean/std from Standardizer.fit(X).
    Minimises mean log-loss + l2 * ||w||^2 / 2 (bias unpenalised).
    """
    Z = Standardizer.fit(X).transform(X)
    y = np.asarray(y, dtype=float)
    d = Z.shape[1]

    def loss(p: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = p[:d], p[d]
        z = Z @ w + b
        # log(1 + e^z) - y z, computed stably
        value = np.mean(np.logaddexp(0.0, z) - y * z) + l2 * (w @ w) / 2
        r = _sigmoid(z) - y
        return float(value), np.append(Z.T @ r / len(y) + l2 * w, r.mean())

    res = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def cv_aurc_logistic(
    X: np.ndarray,
    error: Sequence[bool],
    ids: Sequence[str],
    folds: int = 5,
    seed: int = 42,
) -> float:
    """AURC of out-of-fold logistic probabilities (folds stratified by error, seeded)."""
    err = np.asarray(error, dtype=bool)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(err), dtype=int)
    for label in (False, True):
        idx = rng.permutation(np.flatnonzero(err == label))
        fold_of[idx] = np.arange(len(idx)) % folds
    prob = np.empty(len(err))
    for f in range(folds):
        test = fold_of == f
        train = ~test
        w, b = fit_logistic(X[train], ~err[train])
        prob[test] = _sigmoid(Standardizer.fit(X[train]).transform(X[test]) @ w + b)
    return aurc(prob, err, ids)
