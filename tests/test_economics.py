"""Mathematical-correctness tests for the expected-profit decision framework."""

import numpy as np

from creditrisk.economics import (
    EconomicAssumptions,
    optimal_threshold,
    portfolio_outcome,
    sweep_thresholds,
)


def test_analytic_threshold_formula():
    a = EconomicAssumptions(interest_rate=0.15, lgd=0.65)
    assert abs(a.analytic_threshold - 0.15 / 0.80) < 1e-12


def test_revenue_and_loss_scale_with_ead():
    a = EconomicAssumptions(interest_rate=0.1, lgd=0.5, ead=10_000)
    assert a.revenue_good == 1_000.0
    assert a.loss_default == 5_000.0


def test_threshold_zero_approves_nobody():
    pd_pred = np.array([0.01, 0.2, 0.9])
    y = np.array([0, 0, 1])
    o = portfolio_outcome(pd_pred, y, 0.0, EconomicAssumptions())
    assert o.approval_rate == 0.0
    assert o.realized_profit_per_app == 0.0
    assert o.approved_default_rate == 0.0


def test_realized_profit_closed_form():
    # 3 approved: two good (+rev each), one default (-loss). Threshold 1.0 approves all.
    a = EconomicAssumptions(interest_rate=0.1, lgd=0.5, ead=10_000)  # rev 1000, loss 5000
    pd_pred = np.array([0.1, 0.2, 0.3])
    y = np.array([0, 0, 1])
    o = portfolio_outcome(pd_pred, y, 1.0, a)
    # (1000 + 1000 - 5000) / 3 applications
    assert abs(o.realized_profit_per_app - (-3000.0 / 3)) < 1e-9
    assert abs(o.realized_loss_per_app - 5000.0 / 3) < 1e-9
    assert abs(o.approved_default_rate - 1 / 3) < 1e-9


def test_optimal_threshold_respects_risk_constraint():
    rng = np.random.default_rng(0)
    pd_pred = rng.random(2000)
    # Defaults concentrated at high PD, so a lower threshold lowers approved DR.
    y = (rng.random(2000) < pd_pred).astype(int)
    a = EconomicAssumptions(interest_rate=0.15, lgd=0.65)
    cap = 0.05
    o = optimal_threshold(pd_pred, y, a, max_approved_default_rate=cap)
    assert o.approved_default_rate <= cap + 1e-9


def test_sweep_is_monotone_in_approval_rate():
    rng = np.random.default_rng(1)
    pd_pred = rng.random(1000)
    y = rng.integers(0, 2, size=1000)
    df = sweep_thresholds(pd_pred, y, EconomicAssumptions(), grid=np.linspace(0, 1, 50))
    # A higher threshold can only approve more borrowers.
    assert np.all(np.diff(df["approval_rate"].to_numpy()) >= -1e-12)
