"""Correctness and determinism tests for the Monte Carlo portfolio simulation."""

import numpy as np

from creditrisk.simulation import (
    convergence_table,
    expected_shortfall,
    risk_metrics,
    simulate_portfolio_losses,
    value_at_risk,
)


def _book(n=300, seed=0):
    rng = np.random.default_rng(seed)
    pd = rng.uniform(0.02, 0.15, size=n)
    ead = np.full(n, 10_000.0)
    return pd, ead


def test_expected_loss_matches_analytic_both_models():
    """EL depends only on marginal PDs, so rho must not change it (within MC noise)."""
    pd, ead = _book()
    lgd = 0.65
    analytic = (pd * lgd * ead).sum()
    for rho in (0.0, 0.20):
        losses = simulate_portfolio_losses(
            pd, ead, lgd, rho, 40_000, np.random.default_rng(1))
        assert abs(losses.mean() - analytic) / analytic < 0.03


def test_correlation_fattens_tail_not_mean():
    pd, ead = _book()
    lgd = 0.65
    indep = simulate_portfolio_losses(pd, ead, lgd, 0.0, 40_000, np.random.default_rng(2))
    corr = simulate_portfolio_losses(pd, ead, lgd, 0.25, 40_000, np.random.default_rng(2))
    # Means close...
    assert abs(indep.mean() - corr.mean()) / indep.mean() < 0.05
    # ...but the correlated tail is materially heavier.
    assert value_at_risk(corr, 0.99) > 1.3 * value_at_risk(indep, 0.99)


def test_es_at_least_var_and_var_monotone():
    pd, ead = _book()
    losses = simulate_portfolio_losses(pd, ead, 0.65, 0.1, 20_000, np.random.default_rng(3))
    assert expected_shortfall(losses, 0.99) >= value_at_risk(losses, 0.99)
    assert value_at_risk(losses, 0.99) >= value_at_risk(losses, 0.95)


def test_recession_shift_increases_losses():
    pd, ead = _book()
    base = simulate_portfolio_losses(pd, ead, 0.65, 0.1, 20_000, np.random.default_rng(4))
    rec = simulate_portfolio_losses(pd, ead, 0.65, 0.1, 20_000, np.random.default_rng(4),
                                    systematic_shift=-1.0)
    assert rec.mean() > base.mean()


def test_simulation_is_reproducible():
    pd, ead = _book()
    a = simulate_portfolio_losses(pd, ead, 0.65, 0.1, 5_000, np.random.default_rng(99))
    b = simulate_portfolio_losses(pd, ead, 0.65, 0.1, 5_000, np.random.default_rng(99))
    assert np.array_equal(a, b)


def test_rho_zero_recovers_independent_default_rate():
    """With rho=0 and no shift, realized default fraction ~ mean PD."""
    pd = np.full(2000, 0.1)
    ead = np.ones(2000)
    losses = simulate_portfolio_losses(pd, ead, 1.0, 0.0, 5_000, np.random.default_rng(5))
    # loss per draw == number of defaults (ead=lgd=1); mean/n ~ PD
    assert abs(losses.mean() / 2000 - 0.1) < 0.01


def test_convergence_std_shrinks_with_more_sims():
    pd, ead = _book()
    rows = convergence_table(pd, ead, 0.65, 0.1, [500, 20_000], [1, 2, 3, 4, 5])
    assert rows[-1]["EL_std_across_seeds"] < rows[0]["EL_std_across_seeds"]


def test_rho_out_of_range_raises():
    pd, ead = _book()
    try:
        simulate_portfolio_losses(pd, ead, 0.65, 1.0, 10, np.random.default_rng(0))
        assert False, "rho=1.0 should raise"
    except ValueError:
        pass
