"""Deterministic tests for the stress-test logic (no data file, no trained model).

A duck-typed pipe stands in for the real one so these run in CI without the Kaggle
CSV: the shocks and their monotonic effect on predicted risk are what we pin down.
"""

import numpy as np
import pandas as pd

from creditrisk.config import RAW_FEATURES
from stress_test import apply_scenario, run_stress_test


def _raw_frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    data = {c: rng.random(n) for c in RAW_FEATURES}
    data["RevolvingUtilizationOfUnsecuredLines"] = rng.uniform(0.1, 1.0, n)
    data["MonthlyIncome"] = rng.uniform(2000, 9000, n)
    data["DebtRatio"] = rng.uniform(0.1, 0.9, n)
    data["NumberOfTimes90DaysLate"] = rng.integers(0, 3, n).astype(float)
    return pd.DataFrame(data)


def test_apply_scenario_shocks_move_the_right_way():
    X = _raw_frame()
    s = apply_scenario(X, income_mult=0.75, util_mult=1.30, debt_mult=1.25, delinq_add=1)
    assert (s["MonthlyIncome"] < X["MonthlyIncome"]).all()          # income falls
    assert (s["DebtRatio"] >= X["DebtRatio"]).all()                 # debt rises
    assert s["RevolvingUtilizationOfUnsecuredLines"].max() <= 2.0   # utilization capped
    assert (s["NumberOfTimes90DaysLate"] == X["NumberOfTimes90DaysLate"] + 1).all()


class _FakePipe:
    """Predicted PD rises with utilization and 90-day-late count."""

    def predict_proba(self, X):
        score = (0.05
                 + 0.20 * X["RevolvingUtilizationOfUnsecuredLines"].clip(0, 2)
                 + 0.10 * X["NumberOfTimes90DaysLate"])
        p = np.clip(score.to_numpy(), 0.0, 0.99)
        return np.column_stack([1 - p, p])


def test_stress_default_rate_monotonic_and_approval_falls():
    X = _raw_frame()
    df = run_stress_test(_FakePipe(), X, threshold=0.20)
    pd_rate = df["Pred. Default Rate"]
    approval = df[[c for c in df.columns if c.startswith("Approval Rate")][0]]
    # Worsening scenarios raise predicted default rate...
    assert pd_rate["Baseline"] < pd_rate["Mild Recession"] < pd_rate["Severe Recession"]
    # ...and lower the approval rate.
    assert approval["Baseline"] > approval["Mild Recession"] > approval["Severe Recession"]
    # Expected loss tracks the default rate exactly (mean PD * LGD * EAD).
    assert df["Expected Loss / Loan"].is_monotonic_increasing
