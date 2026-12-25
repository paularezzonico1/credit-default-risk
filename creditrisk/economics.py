"""Expected-profit / expected-loss framework for the lending decision.

The original pipeline approved a borrower when the predicted default probability was
below a hand-picked 0.20. This module replaces that heuristic with an economic
decision rule: approve a loan when its *expected profit* is positive, given the
probability of default (PD), loss given default (LGD), exposure at default (EAD), the
interest margin earned on a performing loan, and the opportunity cost of turning away
a good borrower.

For a calibrated PD, the expected profit of approving one loan is

    E[profit | approve] = (1 - PD) * revenue_good - PD * loss_default
                        = (1 - PD) * r * EAD - PD * LGD * EAD

which is positive exactly when ``PD < r / (r + LGD)``. That closed form is the
profit-maximizing threshold; everything else here measures realized portfolio
outcomes against actual defaults so the analytic optimum can be checked empirically.

All figures are illustrative assumptions, not vendor or regulatory values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EconomicAssumptions:
    """Per-loan economics. ``interest_rate`` is the margin earned over a performing
    loan's life as a fraction of EAD; ``lgd`` the fraction of EAD lost on default."""

    name: str = "base"
    interest_rate: float = 0.15
    lgd: float = 0.65
    ead: float = 10_000.0

    @property
    def revenue_good(self) -> float:
        """Profit from a loan that performs."""
        return self.interest_rate * self.ead

    @property
    def loss_default(self) -> float:
        """Loss from a loan that defaults."""
        return self.lgd * self.ead

    @property
    def analytic_threshold(self) -> float:
        """PD at which expected profit is zero: ``r / (r + LGD)``."""
        return self.interest_rate / (self.interest_rate + self.lgd)


@dataclass(frozen=True)
class PortfolioOutcome:
    threshold: float
    approval_rate: float
    approved_default_rate: float
    realized_profit_per_app: float      # realized profit / all applications
    realized_profit_per_approved: float
    realized_loss_per_app: float        # realized default loss / all applications
    expected_profit_per_app: float      # model's own expectation (uses PD)
    opportunity_cost_per_app: float     # forgone margin on declined good borrowers


def portfolio_outcome(
    pd_pred: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    assump: EconomicAssumptions,
) -> PortfolioOutcome:
    """Approve where ``pd_pred < threshold``; score realized vs expected economics."""
    pd_pred = np.asarray(pd_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    approved = pd_pred < threshold
    n_appr = int(approved.sum())

    if n_appr > 0:
        outcomes = np.where(y_true[approved] == 0, assump.revenue_good, -assump.loss_default)
        realized_total = float(outcomes.sum())
        approved_dr = float(y_true[approved].mean())
        pda = pd_pred[approved]
        expected_total = float(
            ((1 - pda) * assump.revenue_good - pda * assump.loss_default).sum()
        )
        realized_loss_total = float((y_true[approved] == 1).sum() * assump.loss_default)
    else:
        realized_total = expected_total = realized_loss_total = 0.0
        approved_dr = 0.0

    # Opportunity cost: performing borrowers we declined earn nothing.
    declined_good = int(((~approved) & (y_true == 0)).sum())
    opp_cost_total = declined_good * assump.revenue_good

    return PortfolioOutcome(
        threshold=float(threshold),
        approval_rate=n_appr / n,
        approved_default_rate=approved_dr,
        realized_profit_per_app=realized_total / n,
        realized_profit_per_approved=(realized_total / n_appr) if n_appr else 0.0,
        realized_loss_per_app=realized_loss_total / n,
        expected_profit_per_app=expected_total / n,
        opportunity_cost_per_app=opp_cost_total / n,
    )


def sweep_thresholds(
    pd_pred: np.ndarray,
    y_true: np.ndarray,
    assump: EconomicAssumptions,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Realized/expected portfolio economics across a grid of PD thresholds."""
    if grid is None:
        grid = np.linspace(0.0, 1.0, 101)
    rows = [vars(portfolio_outcome(pd_pred, y_true, t, assump)) for t in grid]
    return pd.DataFrame(rows)


def optimal_threshold(
    pd_pred: np.ndarray,
    y_true: np.ndarray,
    assump: EconomicAssumptions,
    grid: np.ndarray | None = None,
    max_approved_default_rate: float | None = None,
) -> PortfolioOutcome:
    """Threshold maximizing realized profit per application.

    If ``max_approved_default_rate`` is given, only thresholds whose approved book
    stays at or below that default rate are eligible (a portfolio risk constraint).
    Returns the full outcome at the chosen threshold.
    """
    df = sweep_thresholds(pd_pred, y_true, assump, grid)
    eligible = df
    if max_approved_default_rate is not None:
        eligible = df[df["approved_default_rate"] <= max_approved_default_rate]
        if eligible.empty:  # fall back to the strictest row (approve no one)
            eligible = df.nsmallest(1, "approval_rate")
    best = eligible.loc[eligible["realized_profit_per_app"].idxmax()]
    return portfolio_outcome(pd_pred, y_true, float(best["threshold"]), assump)
