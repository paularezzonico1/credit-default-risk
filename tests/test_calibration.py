"""Mathematical-correctness tests for the calibration metrics.

These pin the metric implementations to closed-form values on hand-built inputs, so
a future refactor cannot silently change what Brier / ECE / reliability mean.
"""

import numpy as np

from creditrisk.calibration import (
    compute_metrics,
    expected_calibration_error,
    reliability_curve,
)


def test_ece_perfectly_calibrated_is_zero():
    # Two bins, each with confidence == observed frequency.
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    y_true = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == 0.0


def test_ece_worst_case_is_one():
    # Maximal miscalibration: certain of default, never defaults.
    y_prob = np.full(50, 1.0)
    y_true = np.zeros(50, dtype=int)
    assert abs(expected_calibration_error(y_true, y_prob, n_bins=10) - 1.0) < 1e-12


def test_ece_within_unit_interval():
    rng = np.random.default_rng(0)
    y_prob = rng.random(500)
    y_true = rng.integers(0, 2, size=500)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert 0.0 <= ece <= 1.0


def test_brier_of_perfect_prediction_is_zero():
    y_true = np.array([0, 1, 0, 1, 1])
    y_prob = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    m = compute_metrics("perfect", y_true, y_prob)
    assert m.brier < 1e-6


def test_brier_of_constant_half_on_balanced_is_quarter():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.full(4, 0.5)
    m = compute_metrics("half", y_true, y_prob)
    assert abs(m.brier - 0.25) < 1e-12


def test_reliability_curve_shapes_and_counts():
    rng = np.random.default_rng(1)
    y_prob = rng.random(1000)
    y_true = (rng.random(1000) < y_prob).astype(int)  # roughly calibrated
    curve = reliability_curve(y_true, y_prob, n_bins=10)
    assert len(curve.mean_pred) == len(curve.frac_pos) == len(curve.count)
    assert curve.count.sum() == 1000  # every point lands in exactly one bin
    assert np.all((curve.frac_pos >= 0) & (curve.frac_pos <= 1))
