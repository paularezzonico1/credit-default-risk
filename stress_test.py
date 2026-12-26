"""Macroeconomic stress testing for the credit-default-risk portfolio.

Re-scores the stratified hold-out portfolio under three scenarios (baseline, mild
recession, severe recession) by shocking income down and utilization / debt /
delinquency up, then reports the predicted default rate, approval rate at the
production threshold, and expected loss per loan.

Rebuilt on the leakage-safe ``creditrisk`` pipeline (the old version fit K-Means on
the full dataset and used a row-order split). This is illustrative multiplier-shock
scenario analysis -- a sensitivity study, not a calibrated macro model, and distinct
from the Monte Carlo portfolio simulation in ``experiments/run_portfolio_simulation.py``.
The same shock definitions drive the drift analysis in ``experiments/run_inference.py``.

    python train_model.py
    python stress_test.py
"""

from __future__ import annotations

import os

import joblib
import pandas as pd

from creditrisk.config import ExperimentConfig
from creditrisk.pipeline import load_raw, make_splits
from train_model import fit_production_pipeline

# Loss-given-default and exposure-at-default (illustrative figures).
LGD = 0.65
EAD = 10_000
_FALLBACK_PARAMS = {"learning_rate": 0.1, "max_depth": 4, "n_estimators": 100}

# Scenario shocks: income multiplier, utilization/debt multipliers, and an additive
# bump to the delinquency counters.
SCENARIOS = {
    "Baseline":         dict(income_mult=1.00, util_mult=1.00, debt_mult=1.00, delinq_add=0),
    "Mild Recession":   dict(income_mult=0.90, util_mult=1.15, debt_mult=1.10, delinq_add=0),
    "Severe Recession": dict(income_mult=0.75, util_mult=1.30, debt_mult=1.25, delinq_add=1),
}

DELINQUENCY_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def apply_scenario(Xdf, income_mult, util_mult, debt_mult, delinq_add):
    """Return a shocked copy of the raw-feature frame.

    Income shrinks, utilization/debt rise (utilization capped at 2.0), and the
    delinquency counters climb. The leakage-safe pipeline re-derives each borrower's
    K-Means segment internally when it scores the shocked frame.
    """
    s = Xdf.copy()
    s["MonthlyIncome"] *= income_mult
    s["RevolvingUtilizationOfUnsecuredLines"] = (
        s["RevolvingUtilizationOfUnsecuredLines"] * util_mult
    ).clip(upper=2.0)
    s["DebtRatio"] *= debt_mult
    for col in DELINQUENCY_COLS:
        s[col] = s[col] + delinq_add
    return s


def run_stress_test(pipe, X_test, threshold):
    """Score the hold-out portfolio under every scenario; return a summary DataFrame."""
    rows = []
    for name, shock in SCENARIOS.items():
        Xs = apply_scenario(X_test, **shock)
        proba = pipe.predict_proba(Xs)[:, 1]
        rows.append({
            "Scenario": name,
            "Pred. Default Rate": proba.mean(),
            f"Approval Rate @{threshold}": (proba < threshold).mean(),
            "Expected Loss / Loan": proba.mean() * LGD * EAD,
        })
    return pd.DataFrame(rows).set_index("Scenario")


def plot_stress_test(stress_df, out_path):
    """Save the three-panel stress-test bar chart used in the README."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = ["seagreen", "orange", "firebrick"]
    approval_col = [c for c in stress_df.columns if c.startswith("Approval Rate")][0]

    stress_df["Pred. Default Rate"].plot(kind="bar", ax=axes[0], color=colors)
    axes[0].set_title("Predicted Default Rate"); axes[0].set_ylabel("Rate")
    stress_df[approval_col].plot(kind="bar", ax=axes[1], color=colors)
    axes[1].set_title(approval_col)
    stress_df["Expected Loss / Loan"].plot(kind="bar", ax=axes[2], color=colors)
    axes[2].set_title("Expected Loss per Loan ($)")
    for ax in axes:
        ax.set_xticklabels(stress_df.index, rotation=15, ha="right")
        ax.set_xlabel("")
    plt.suptitle("Portfolio Stress Test — Three Macroeconomic Scenarios", fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to {out_path}")


def main(config: ExperimentConfig | None = None, save_chart: bool = True):
    """Rebuild the leakage-safe hold-out portfolio and run the stress test."""
    config = config or ExperimentConfig()
    config.ensure_dirs()

    df = load_raw(config.data_path)
    splits = make_splits(df, config)
    meta_path = config.models_dir / "metadata.joblib"
    meta = joblib.load(meta_path) if meta_path.exists() else {}
    params = meta.get("xgb_params", _FALLBACK_PARAMS)
    threshold = float(meta.get("threshold", config.threshold))

    pipe = fit_production_pipeline(splits.X_train, splits.y_train, params, config)
    stress_df = run_stress_test(pipe, splits.X_test, threshold)
    print("\nPortfolio stress test (leakage-safe stratified hold-out):")
    print(stress_df.round(3).to_string())

    if save_chart:
        plot_stress_test(stress_df, os.path.join(config.images_dir, "stress_test.png"))
    return stress_df


if __name__ == "__main__":
    main()
