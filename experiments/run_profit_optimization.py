"""Financial decision optimization (workstream 2).

Replaces the heuristic 0.20 cut-off with an expected-profit decision rule and shows,
on the hold-out test portfolio, how profit, approval rate, and realized loss move
with the threshold -- under several interest-margin assumptions and a portfolio risk
constraint.

Run (after `python train_model.py`):
    python experiments/run_profit_optimization.py
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from creditrisk.config import ExperimentConfig  # noqa: E402
from creditrisk.economics import (  # noqa: E402
    EconomicAssumptions,
    optimal_threshold,
    portfolio_outcome,
    sweep_thresholds,
)
from creditrisk.pipeline import load_raw, make_splits  # noqa: E402
from train_model import fit_production_pipeline  # noqa: E402

_FALLBACK_PARAMS = {"learning_rate": 0.1, "max_depth": 4, "n_estimators": 100}

SCENARIOS = [
    EconomicAssumptions(name="thin margin (r=8%)", interest_rate=0.08),
    EconomicAssumptions(name="base (r=15%)", interest_rate=0.15),
    EconomicAssumptions(name="high margin (r=25%)", interest_rate=0.25),
]
HEURISTIC = 0.20
MAX_APPROVED_DR = 0.05  # portfolio risk constraint: approved book <= 5% default rate


def _pd_on_test(config: ExperimentConfig):
    df = load_raw(config.data_path)
    splits = make_splits(df, config)
    meta_path = config.models_dir / "metadata.joblib"
    params = (joblib.load(meta_path).get("xgb_params", _FALLBACK_PARAMS)
              if meta_path.exists() else _FALLBACK_PARAMS)
    pipe = fit_production_pipeline(splits.X_train, splits.y_train, params, config)
    pd_pred = pipe.predict_proba(splits.X_test)[:, 1]
    return pd_pred, splits.y_test.to_numpy()


def plot_sensitivity(pd_pred, y_true, assump, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.linspace(0.0, 1.0, 201)
    df = sweep_thresholds(pd_pred, y_true, assump, grid)
    best = optimal_threshold(pd_pred, y_true, assump, grid)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].plot(df["threshold"], df["realized_profit_per_app"], color="#2e86ab", lw=2)
    axes[0].axvline(best.threshold, ls="--", color="#2e86ab",
                    label=f"empirical opt {best.threshold:.2f}")
    axes[0].axvline(assump.analytic_threshold, ls=":", color="#555",
                    label=f"analytic {assump.analytic_threshold:.2f}")
    axes[0].axvline(HEURISTIC, ls="--", color="#d1495b", alpha=0.7,
                    label=f"heuristic {HEURISTIC:.2f}")
    axes[0].set_title("Realized profit / application ($)"); axes[0].legend(frameon=False)
    axes[1].plot(df["threshold"], df["approval_rate"], color="#edae49", lw=2)
    axes[1].set_title("Approval rate")
    axes[2].plot(df["threshold"], df["realized_loss_per_app"], color="#d1495b", lw=2)
    axes[2].set_title("Realized default loss / application ($)")
    for ax in axes:
        ax.set_xlabel("PD approval threshold"); ax.grid(alpha=0.25); ax.set_xlim(0, 1)
    fig.suptitle(f"Lending threshold sensitivity — {assump.name}", fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sensitivity curves to {out_path}")


def run(config: ExperimentConfig | None = None) -> dict:
    config = config or ExperimentConfig()
    config.ensure_dirs()
    pd_pred, y_test = _pd_on_test(config)
    n = len(y_test)
    print(f"Decision optimization on {n:,} hold-out borrowers "
          f"(base default rate {y_test.mean():.2%}).\n")

    report_rows = []
    for a in SCENARIOS:
        opt = optimal_threshold(pd_pred, y_test, a)
        constrained = optimal_threshold(pd_pred, y_test, a,
                                        max_approved_default_rate=MAX_APPROVED_DR)
        heur = portfolio_outcome(pd_pred, y_test, HEURISTIC, a)
        print(f"=== {a.name} | analytic PD* = {a.analytic_threshold:.3f} ===")
        print(f"{'policy':<26}{'thr':>6}{'approve':>9}{'appr.DR':>9}"
              f"{'profit/app':>12}{'loss/app':>10}")
        for label, o in [
            ("heuristic 0.20", heur),
            ("profit-optimal", opt),
            (f"constrained DR<={MAX_APPROVED_DR:.0%}", constrained),
        ]:
            print(f"{label:<26}{o.threshold:>6.2f}{o.approval_rate:>9.2%}"
                  f"{o.approved_default_rate:>9.2%}"
                  f"{o.realized_profit_per_app:>12.2f}{o.realized_loss_per_app:>10.2f}")
        print()
        report_rows.append((a, heur, opt, constrained))

    base = next(a for a in SCENARIOS if a.name.startswith("base"))
    plot_sensitivity(pd_pred, y_test, base,
                     os.path.join(config.images_dir, "profit_sensitivity.png"))
    _write_report(config, report_rows, y_test, base)
    return {"scenarios": [a.name for a in SCENARIOS]}


def _write_report(config, report_rows, y_test, base) -> None:
    lines = [
        "# Decision finding — a profit rule beats the hand-picked threshold",
        "",
        "**Workstream 2.** The original pipeline approved a loan when predicted PD < "
        "0.20, a hand-picked cut-off. Here the rule is economic: approve when expected "
        "profit is positive, i.e. **PD < r / (r + LGD)** for interest margin r and loss "
        "given default LGD. Below, realized outcomes are scored against actual defaults "
        f"on the {len(y_test):,}-row hold-out set (base default rate {y_test.mean():.2%}).",
        "",
        "LGD = 0.65, EAD = $10,000 (illustrative, not vendor figures).",
        "",
    ]
    for a, heur, opt, constrained in report_rows:
        lines += [
            f"## {a.name} — analytic PD\\* = {a.analytic_threshold:.3f}",
            "",
            "| Policy | Threshold | Approval | Approved default rate | "
            "Realized profit / app | Realized loss / app |",
            "|---|---|---|---|---|---|",
        ]
        for label, o in [("Heuristic 0.20", heur), ("Profit-optimal", opt),
                         (f"Constrained (approved DR ≤ {MAX_APPROVED_DR:.0%})", constrained)]:
            lines.append(
                f"| {label} | {o.threshold:.2f} | {o.approval_rate:.2%} | "
                f"{o.approved_default_rate:.2%} | ${o.realized_profit_per_app:,.2f} | "
                f"${o.realized_loss_per_app:,.2f} |")
        lines.append("")
    lines += [
        "## Reading it",
        "",
        "- The **profit-optimal** threshold tracks the analytic `r/(r+LGD)` closely, "
        "confirming the model's probabilities are usable for decisions (consistent with "
        "the calibration finding).",
        "- A **thinner margin pushes the threshold down** (be pickier: each default "
        "costs more relative to the interest a good loan earns); a **fatter margin "
        "pushes it up** (approve more).",
        "- Under the base margin the old 0.20 heuristic lands near the profit-optimal "
        "point, so it was a reasonable guess — but it is margin-specific and has no "
        "risk constraint. The **constrained** row shows the highest-profit threshold "
        f"that keeps the approved book's default rate at or below {MAX_APPROVED_DR:.0%}.",
        "- These are **expected/realized economics on a static test set**, not a "
        "forward P&L; opportunity cost of declining good borrowers is tracked but a "
        "real book also prices risk and reprices over time.",
        "",
        "See `images/profit_sensitivity.png`. _Regenerate: "
        "`python experiments/run_profit_optimization.py`._",
    ]
    out = config.reports_dir / "profit_optimization.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    run()
