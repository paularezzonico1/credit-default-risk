"""Statistical inference and robustness (workstream 4).

Point estimates without uncertainty invite over-claiming. This module attaches
confidence intervals (via the bootstrap) to the numbers the project reports, and
provides a population-stability metric for feature/score drift under stress.

- ``bootstrap_ci`` / ``bootstrap_auc``: percentile-bootstrap CI for any metric.
- ``bootstrap_auc_difference``: a *paired* bootstrap of the AUC gap between two models
  (same resampled rows for both), with the fraction of resamples favoring model A --
  an honest "is the difference real?" without dressing it up as a p-value.
- ``population_stability_index``: the standard credit-risk PSI for how far a stressed
  distribution has moved from a baseline.

Every function takes an explicit ``numpy.random.Generator``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class Interval:
    point: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}]"


def bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> Interval:
    """Percentile-bootstrap CI for a one-sample statistic (e.g. mean loss)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    point = float(statistic(values))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = statistic(values[idx])
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return Interval(point, lo, hi)


def bootstrap_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> Interval:
    """Percentile-bootstrap CI for ROC-AUC (resamples rows with replacement)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    point = float(roc_auc_score(y_true, y_score))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y_true[idx].min() == y_true[idx].max():
            continue  # a degenerate one-class resample has no AUC
        boots.append(roc_auc_score(y_true[idx], y_score[idx]))
    arr = np.asarray(boots)
    return Interval(point, float(np.quantile(arr, alpha / 2)),
                    float(np.quantile(arr, 1 - alpha / 2)))


@dataclass(frozen=True)
class DifferenceResult:
    diff: float          # AUC(a) - AUC(b)
    lo: float
    hi: float
    prob_a_better: float  # fraction of resamples with AUC(a) > AUC(b)


def bootstrap_auc_difference(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> DifferenceResult:
    """Paired bootstrap of AUC(a) - AUC(b): the SAME resampled rows score both models,
    so the CI reflects the correlated comparison rather than two independent ones."""
    y_true = np.asarray(y_true, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    n = len(y_true)
    diff = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        da = roc_auc_score(y_true[idx], score_a[idx])
        db = roc_auc_score(y_true[idx], score_b[idx])
        diffs.append(da - db)
    arr = np.asarray(diffs)
    return DifferenceResult(
        diff=diff,
        lo=float(np.quantile(arr, alpha / 2)),
        hi=float(np.quantile(arr, 1 - alpha / 2)),
        prob_a_better=float((arr > 0).mean()),
    )


def population_stability_index(
    baseline: np.ndarray, stressed: np.ndarray, bins: int = 10
) -> float:
    """PSI between a baseline and a stressed distribution, binned on baseline quantiles.

    PSI = sum (a% - b%) * ln(a% / b%). Rules of thumb: < 0.1 no real shift,
    0.1-0.25 moderate, > 0.25 major. Always >= 0; 0 for identical distributions.
    """
    baseline = np.asarray(baseline, dtype=float)
    stressed = np.asarray(stressed, dtype=float)
    edges = np.quantile(baseline, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    b_counts = np.histogram(baseline, bins=edges)[0] / len(baseline)
    s_counts = np.histogram(stressed, bins=edges)[0] / len(stressed)
    eps = 1e-6
    b_counts = np.clip(b_counts, eps, None)
    s_counts = np.clip(s_counts, eps, None)
    return float(np.sum((s_counts - b_counts) * np.log(s_counts / b_counts)))
