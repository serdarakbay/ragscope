"""Paired significance statistics over per-query scores, bootstrap CIs and Cohen's kappa."""

from collections.abc import Sequence

import numpy as np


def _diff(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    return a - b


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean of (a - b) and its percentile bootstrap (1 - alpha) CI, resampling queries."""
    return bootstrap_ci(_diff(a, b), n_resamples, seed, alpha)


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 10_000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean of `values` and its percentile bootstrap (1 - alpha) CI."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def paired_randomization_test(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, seed: int = 42
) -> float:
    """Two-sided p-value. Under H0 the sign of each per-query difference is a coin flip."""
    d = _diff(a, b)
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    count = int(np.sum(null >= observed - 1e-12))
    return (count + 1) / (n_resamples + 1)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def _kappa_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cohen's kappa for each row of two 2-D boolean arrays (one rater per array)."""
    po = (a == b).mean(axis=1)
    pa, pb = a.mean(axis=1), b.mean(axis=1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    # pe = 1 only when both raters give every item the same single label: perfect agreement.
    safe = np.where(pe < 1, 1 - pe, 1.0)
    return np.where(pe < 1, (po - pe) / safe, 1.0)


def _paired_bools(a: Sequence[bool], b: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"paired labels differ in shape: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("kappa needs at least one labelled item")
    return a, b


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa of two raters' yes/no labels on the same items: (po - pe) / (1 - pe)."""
    a, b = _paired_bools(a, b)
    return float(_kappa_rows(a[None, :], b[None, :])[0])


def kappa_ci(
    a: Sequence[bool],
    b: Sequence[bool],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Cohen's kappa and its percentile bootstrap (1 - alpha) CI, resampling items."""
    a, b = _paired_bools(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    kappas = _kappa_rows(a[idx], b[idx])
    lo, hi = np.percentile(kappas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return cohen_kappa(a, b), float(lo), float(hi)
