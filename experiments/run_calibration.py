"""Probability calibration experiment (workstream 1).

Compares the uncalibrated XGBoost against Platt scaling and isotonic regression on
predicted default probabilities, measured with Brier score, log loss, expected
calibration error (ECE), and a reliability diagram.

Leakage control: the base model is trained on the ``fit`` split only; both
calibrators are fit on the disjoint ``calib`` split (data the base model never
saw); every number is reported on the untouched ``test`` split. ROC-AUC is shown
for each to confirm calibration does not harm ranking.

Run (after `python train_model.py`):
    python experiments/run_calibration.py
"""

from __future__ import annotations

import os
import sys

import joblib
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from creditrisk.calibration import (  # noqa: E402
    compute_metrics,
    fit_calibrators,
    positive_proba,
    reliability_curve,
)
from creditrisk.config import ExperimentConfig  # noqa: E402
from creditrisk.pipeline import load_raw, make_splits  # noqa: E402
from train_model import fit_production_pipeline  # noqa: E402

_FALLBACK_PARAMS = {"learning_rate": 0.1, "max_depth": 4, "n_estimators": 100}


def _load_params(config: ExperimentConfig) -> dict:
    meta_path = config.models_dir / "metadata.joblib"
    if meta_path.exists():
        meta = joblib.load(meta_path)
        if "xgb_params" in meta:
            return meta["xgb_params"]
    return _FALLBACK_PARAMS


def plot_reliability(curves: dict, out_path, n_bins: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1.4, label="Perfectly calibrated")
    colors = {"Uncalibrated": "#d1495b", "Platt (sigmoid)": "#edae49",
              "Isotonic": "#2e86ab"}
    for name, curve in curves.items():
        ax.plot(curve.mean_pred, curve.frac_pos, "o-", ms=5, lw=1.8,
                color=colors.get(name), label=name)
    ax.set_xlabel("Mean predicted probability of default")
    ax.set_ylabel("Observed default frequency")
    ax.set_title(f"Reliability diagram ({n_bins} bins) — hold-out test set",
                 fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reliability diagram to {out_path}")


def run(config: ExperimentConfig | None = None) -> dict:
    config = config or ExperimentConfig()
    config.ensure_dirs()
    n_bins = config.calibration_bins

    df = load_raw(config.data_path)
    splits = make_splits(df, config)
    params = _load_params(config)

    # Base model: fit split only, so the calibration set is truly held out.
    base = fit_production_pipeline(splits.X_fit, splits.y_fit, params, config)
    calibrators = fit_calibrators(base, splits.X_calib, splits.y_calib)

    y_test = splits.y_test.to_numpy()
    predictors = {"Uncalibrated": base, **calibrators}
    probs = {name: positive_proba(m, splits.X_test) for name, m in predictors.items()}

    metrics = {name: compute_metrics(name, y_test, p, n_bins=n_bins)
               for name, p in probs.items()}
    curves = {name: reliability_curve(y_test, p, n_bins=n_bins)
              for name, p in probs.items()}

    # Report.
    print(f"\nCalibration on the {len(y_test):,}-row hold-out test set "
          f"(base trained on {len(splits.X_fit):,}, calibrators on "
          f"{len(splits.X_calib):,} disjoint rows):\n")
    print(f"{'Method':<18}{'Brier':>10}{'LogLoss':>10}{'ECE':>9}{'ROC-AUC':>10}")
    print("-" * 57)
    for name in predictors:
        m = metrics[name]
        auc = roc_auc_score(y_test, probs[name])
        print(f"{name:<18}{m.brier:>10.5f}{m.log_loss:>10.5f}{m.ece:>9.4f}{auc:>10.4f}")

    best = min(metrics.values(), key=lambda m: m.brier)
    print(f"\nLowest Brier score: {best.name}")

    plot_reliability(curves, os.path.join(config.images_dir, "calibration_reliability.png"),
                     n_bins)

    # Persist the best calibrator for later serving integration.
    if best.name in calibrators:
        joblib.dump(calibrators[best.name], config.models_dir / "calibrator.joblib")
        print(f"Saved best calibrator ({best.name}) to models/calibrator.joblib")

    _write_report(config, metrics, probs, y_test, best, splits)
    return {"metrics": metrics, "best": best.name}


def _write_report(config, metrics, probs, y_test, best, splits) -> None:
    lines = [
        "# Calibration finding — do the predicted probabilities mean what they say?",
        "",
        "**Workstream 1.** ROC-AUC measures ranking; it says nothing about whether a",
        'predicted 20% default risk defaults ~20% of the time. Lending economics '
        "(expected loss, pricing) need the probabilities themselves to be right.",
        "",
        "## Method (leakage-controlled)",
        "",
        f"- Base XGBoost trained on the **fit** split ({len(splits.X_fit):,} rows).",
        f"- Platt (sigmoid) and isotonic calibrators fit on the disjoint **calib** "
        f"split ({len(splits.X_calib):,} rows the base model never saw).",
        f"- All metrics on the untouched **test** split ({len(y_test):,} rows).",
        "- Metrics: Brier score, log loss, expected calibration error (10 bins).",
        "",
        "## Result (hold-out test set)",
        "",
        "| Method | Brier | Log loss | ECE | ROC-AUC |",
        "|---|---|---|---|---|",
    ]
    for name, m in metrics.items():
        auc = roc_auc_score(y_test, probs[name])
        lines.append(f"| {name} | {m.brier:.5f} | {m.log_loss:.5f} | {m.ece:.4f} "
                     f"| {auc:.4f} |")

    uncal = metrics["Uncalibrated"]
    # Honest, data-driven verdict rather than a canned "calibration helps".
    if best.name == "Uncalibrated":
        verdict = (
            f"**The uncalibrated XGBoost is already well-calibrated** (ECE "
            f"{uncal.ece:.4f}, Brier {uncal.brier:.5f}), and neither Platt scaling nor "
            "isotonic regression lowers its Brier score on held-out data \u2014 Platt "
            "makes it worse. This is a transparent negative result: XGBoost trained "
            "with a log-loss objective tends to emit calibrated probabilities here, so "
            "**post-hoc calibration is not warranted** for this model and dataset.")
    else:
        verdict = (
            f"**{best.name} gives the lowest Brier score** ({best.brier:.5f} vs. the "
            f"uncalibrated {uncal.brier:.5f}); it is the recommended calibrator.")
    lines += [
        "",
        verdict,
        "",
        "ROC-AUC is essentially unchanged across methods, as expected: Platt and "
        "isotonic are monotonic, so they re-map probabilities without re-ordering "
        "borrowers \u2014 calibration can only affect the *probabilities*, never the "
        "*ranking*.",
        "",
        "See `images/calibration_reliability.png` for the reliability diagram.",
        "",
        (
            "The best calibrator is serialized to `models/calibrator.joblib` for "
            "optional serving integration (which would shift the "
            "APPROVE/REVIEW/DECLINE bands) \u2014 a deliberate, separate decision not "
            "taken here."
            if best.name != "Uncalibrated"
            else "No calibrator is serialized, because the uncalibrated model wins; "
            "the serving path keeps emitting the raw XGBoost probability."
        ),
        "",
        "_Regenerate: `python experiments/run_calibration.py`._",
    ]
    out = config.reports_dir / "calibration.md"
    os.makedirs(config.reports_dir, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    run()
