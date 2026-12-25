"""Probability calibration: metrics, calibrators, and reliability diagrams.

A credit model's *ranking* quality (ROC-AUC) says nothing about whether a predicted
0.20 really defaults ~20% of the time. Lending economics (expected loss, pricing)
depend on the probabilities being right, not just ordered, so this module measures
and corrects calibration.

Leakage rule enforced by construction: calibrators are fit with ``cv="prefit"`` on a
validation set the base model never trained on (``Splits.X_calib``), and every metric
is reported on the untouched test set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Equal-width-bin ECE: the count-weighted mean gap between confidence and
    observed frequency. 0 is perfect; higher is worse."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin index in [0, n_bins-1]; the interior edges decide membership.
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


@dataclass(frozen=True)
class ReliabilityCurve:
    mean_pred: np.ndarray   # mean predicted prob per non-empty bin
    frac_pos: np.ndarray    # observed default frequency per bin
    count: np.ndarray       # borrowers per bin


def reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> ReliabilityCurve:
    """Per-bin (mean predicted prob, observed frequency, count) for the diagram."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    mp, fp, cnt = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        mp.append(float(y_prob[mask].mean()))
        fp.append(float(y_true[mask].mean()))
        cnt.append(int(mask.sum()))
    return ReliabilityCurve(np.array(mp), np.array(fp), np.array(cnt, dtype=int))


@dataclass(frozen=True)
class CalibrationMetrics:
    name: str
    brier: float
    log_loss: float
    ece: float


def compute_metrics(
    name: str, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> CalibrationMetrics:
    """Brier score, log loss, and ECE for one set of predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1 - 1e-15)
    return CalibrationMetrics(
        name=name,
        brier=float(brier_score_loss(y_true, y_prob)),
        log_loss=float(log_loss(y_true, y_prob, labels=[0, 1])),
        ece=expected_calibration_error(y_true, y_prob, n_bins=n_bins),
    )


def fit_calibrators(prefit_model, X_calib, y_calib) -> dict:
    """Fit Platt (sigmoid) and isotonic calibrators on held-out validation data.

    ``cv="prefit"`` means the base model is used as-is and only the calibration map
    is estimated here, on data disjoint from the base model's training set.
    """
    platt = CalibratedClassifierCV(prefit_model, method="sigmoid", cv="prefit")
    platt.fit(X_calib, y_calib)
    isotonic = CalibratedClassifierCV(prefit_model, method="isotonic", cv="prefit")
    isotonic.fit(X_calib, y_calib)
    return {"Platt (sigmoid)": platt, "Isotonic": isotonic}


def positive_proba(model, X) -> np.ndarray:
    """P(default) column for any fitted classifier/calibrator."""
    return model.predict_proba(X)[:, 1]
