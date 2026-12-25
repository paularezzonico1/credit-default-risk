"""Monte Carlo portfolio credit-risk simulation (workstream 3).

Simulates portfolio loss distributions from borrower-level default probabilities and
measures tail risk. Two default-generating models are compared:

* **Independent Bernoulli** -- each borrower defaults independently with its own PD.
* **One-factor Gaussian copula** (the Vasicek / Basel single-factor model) -- each
  borrower's latent asset return is ``A_i = sqrt(rho) * M + sqrt(1-rho) * Z_i`` with a
  shared systematic factor ``M`` and idiosyncratic ``Z_i``; the borrower defaults when
  ``A_i < Phi^{-1}(PD_i)``. A correlation ``rho = 0`` reduces exactly to the
  independent case; ``rho > 0`` makes defaults cluster, which leaves expected loss
  unchanged but fattens the tail.

A **recession** is modelled as a negative mean shift on the systematic factor ``M``,
which raises default rates jointly across the book. Exposures (EAD) are heterogeneous
per borrower; LGD is constant here but per-borrower-ready.

Tail metrics: expected loss (mean), unexpected loss (std), Value-at-Risk at 95%/99%
(loss quantiles), and Expected Shortfall (mean loss beyond the VaR). Every stochastic
call takes an explicit ``numpy.random.Generator`` for reproducibility, and the sim is
chunked over draws so a large book x many draws does not blow up memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class RiskMetrics:
    expected_loss: float       # mean portfolio loss
    unexpected_loss: float     # std of portfolio loss
    var_95: float
    var_99: float
    es_95: float               # Expected Shortfall (CVaR) at 95%
    es_99: float
    n_sims: int

    def as_row(self) -> dict:
        return {
            "Expected loss": self.expected_loss,
            "Unexpected loss": self.unexpected_loss,
            "VaR 95%": self.var_95,
            "VaR 99%": self.var_99,
            "ES 95%": self.es_95,
            "ES 99%": self.es_99,
        }


def value_at_risk(losses: np.ndarray, q: float) -> float:
    """Loss quantile at level q (e.g. 0.99 for 99% VaR)."""
    return float(np.quantile(losses, q))


def expected_shortfall(losses: np.ndarray, q: float) -> float:
    """Mean loss in the worst (1-q) tail; >= VaR by construction."""
    var = value_at_risk(losses, q)
    tail = losses[losses >= var]
    return float(tail.mean()) if tail.size else var


def risk_metrics(losses: np.ndarray) -> RiskMetrics:
    """Summarize a simulated loss distribution."""
    losses = np.asarray(losses, dtype=float)
    return RiskMetrics(
        expected_loss=float(losses.mean()),
        unexpected_loss=float(losses.std(ddof=1)),
        var_95=value_at_risk(losses, 0.95),
        var_99=value_at_risk(losses, 0.99),
        es_95=expected_shortfall(losses, 0.95),
        es_99=expected_shortfall(losses, 0.99),
        n_sims=len(losses),
    )


def simulate_portfolio_losses(
    pd: np.ndarray,
    ead: np.ndarray,
    lgd: np.ndarray | float,
    rho: float,
    n_sims: int,
    rng: np.random.Generator,
    systematic_shift: float = 0.0,
    chunk: int = 2000,
) -> np.ndarray:
    """Return an array of ``n_sims`` total-portfolio losses.

    ``rho`` is the single-factor asset correlation (0 => independent defaults).
    ``systematic_shift`` is the recession stress: a negative shift lowers the mean of
    the systematic factor so more borrowers breach their default threshold together.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must be in [0, 1)")
    pd = np.clip(np.asarray(pd, dtype=float), 1e-9, 1 - 1e-9)
    ead = np.asarray(ead, dtype=float)
    lgd_arr = np.full_like(pd, float(lgd)) if np.isscalar(lgd) else np.asarray(lgd, float)
    loss_if_default = lgd_arr * ead                 # per-borrower loss on default
    thresholds = norm.ppf(pd)                        # default when A_i < threshold
    sqrt_rho, sqrt_1mrho = np.sqrt(rho), np.sqrt(1.0 - rho)

    losses = np.empty(n_sims, dtype=float)
    done = 0
    while done < n_sims:
        b = min(chunk, n_sims - done)
        m = rng.standard_normal(b) + systematic_shift          # systematic factor
        z = rng.standard_normal((b, pd.size))                  # idiosyncratic
        a = sqrt_rho * m[:, None] + sqrt_1mrho * z
        defaulted = a < thresholds[None, :]
        losses[done:done + b] = defaulted @ loss_if_default    # total loss per draw
        done += b
    return losses


def convergence_table(
    pd: np.ndarray,
    ead: np.ndarray,
    lgd: np.ndarray | float,
    rho: float,
    sim_sizes: list[int],
    seeds: list[int],
    systematic_shift: float = 0.0,
) -> list[dict]:
    """For each ``n_sims``, report the across-seed mean and std of EL and 99% VaR.

    A shrinking across-seed std as ``n_sims`` grows is the Monte Carlo convergence
    evidence the project claims.
    """
    rows = []
    for n_sims in sim_sizes:
        els, vars99 = [], []
        for seed in seeds:
            losses = simulate_portfolio_losses(
                pd, ead, lgd, rho, n_sims, np.random.default_rng(seed),
                systematic_shift=systematic_shift)
            els.append(losses.mean())
            vars99.append(value_at_risk(losses, 0.99))
        rows.append({
            "n_sims": n_sims,
            "EL_mean": float(np.mean(els)),
            "EL_std_across_seeds": float(np.std(els, ddof=1)),
            "VaR99_mean": float(np.mean(vars99)),
            "VaR99_std_across_seeds": float(np.std(vars99, ddof=1)),
        })
    return rows
