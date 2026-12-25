"""Train the credit-default-risk scoring pipeline and persist its artifacts.

This is the standalone, importable counterpart to the project notebook. Rewritten
on top of the typed, leakage-safe ``creditrisk`` package:

    1. Load the "Give Me Some Credit" data.
    2. Build a STRATIFIED, leakage-safe split (imputation + K-Means segmentation are
       fit inside the model pipeline, so no test row informs preprocessing). A
       row-order hold-out is also evaluated, purely to show the effect of the split
       choice -- the original pipeline called its row-order split "time-ordered",
       which this dataset cannot support because it has no date field.
    3. Leakage-safe 5-fold CV of the candidate models; tune XGBoost with GridSearchCV.
    4. Train the production XGBoost and serialize the SAME artifact contract the
       app/API/tests already consume (bare XGBClassifier + K-Means + scaler + meta).

Probability calibration (Brier/log-loss/ECE, Platt vs isotonic) lives in
``experiments/run_calibration.py``, which reuses this pipeline.

Run it directly to regenerate the artifacts::

    python train_model.py
"""

from __future__ import annotations

import os

import joblib
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from creditrisk.config import (
    CLUSTER_FEATURES,
    FEATURES,
    TARGET,
    ExperimentConfig,
    find_project_root,
)
from creditrisk.pipeline import build_pipeline, load_raw, make_splits

# Legacy business threshold (a missed default costs more than a false alarm).
# Phase 2 replaces this heuristic with an expected-profit operating point.
THRESHOLD = 0.20

__all__ = [
    "CLUSTER_FEATURES", "FEATURES", "TARGET", "THRESHOLD",
    "find_project_root", "load_data", "main",
]


# --- data helpers (used by stress_test.py / notebook) ------------------------

def load_data(data_path):
    """Load the raw training CSV (first column is the borrower index)."""
    df = load_raw(data_path)
    print(f"Loaded {df.shape[0]:,} borrowers x {df.shape[1]} columns")
    return df


# --- candidate comparison & tuning (leakage-safe) ----------------------------

def cross_validate_candidates(X_train, y_train, config: ExperimentConfig):
    """5-fold stratified CV (mean +/- std AUC) of the candidates, leakage-safe.

    Each candidate is wrapped in the impute -> cluster -> clf pipeline, so the
    imputation medians and K-Means segmentation are re-fit inside every fold and
    never see the validation fold -- unlike the original full-data CV.
    """
    cv = StratifiedKFold(n_splits=config.n_cv_folds, shuffle=True,
                         random_state=config.random_state)
    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=200)),
        ]),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, random_state=config.random_state,
            eval_metric="logloss", verbosity=0),
        "MLP (64,32)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                  max_iter=80, random_state=config.random_state)),
        ]),
    }
    print(f"\nLeakage-safe 5-fold CV on the {len(X_train):,}-row training set")
    print(f"{'Model':<22}{'Mean AUC':>10}{'Std':>9}")
    print("-" * 41)
    results = {}
    for name, est in candidates.items():
        pipe = build_pipeline(est, config)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        results[name] = scores
        print(f"{name:<22}{scores.mean():>10.4f}{scores.std():>9.4f}")
    return results


def tune_xgboost(X_train, y_train, config: ExperimentConfig):
    """Grid-search XGBoost hyperparameters over the leakage-safe pipeline."""
    base = build_pipeline(
        xgb.XGBClassifier(random_state=config.random_state,
                          eval_metric="logloss", verbosity=0),
        config,
    )
    grid = GridSearchCV(base, config.param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    best = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}
    print(f"\nBest XGBoost params: {best}")
    print(f"Best CV AUC:         {grid.best_score_:.4f}")
    return best


def fit_production_pipeline(X_train, y_train, best_params, config: ExperimentConfig):
    """Fit the full leakage-safe pipeline (impute -> cluster -> XGBoost)."""
    model = xgb.XGBClassifier(**best_params, random_state=config.random_state,
                              eval_metric="logloss", verbosity=0)
    pipe = build_pipeline(model, config)
    pipe.fit(X_train, y_train)
    return pipe


def auc_of(pipe, X, y) -> float:
    return float(roc_auc_score(y, pipe.predict_proba(X)[:, 1]))


# --- orchestration -----------------------------------------------------------

def main(config: ExperimentConfig | None = None):
    """Run the full leakage-safe training pipeline and persist the artifacts."""
    config = config or ExperimentConfig()
    config.ensure_dirs()

    df = load_data(config.data_path)
    splits = make_splits(df, config)

    # Honest split comparison: stratified vs the original row-order hold-out.
    cross_validate_candidates(splits.X_train, splits.y_train, config)
    best = tune_xgboost(splits.X_train, splits.y_train, config)

    prod = fit_production_pipeline(splits.X_train, splits.y_train, best, config)
    test_auc = auc_of(prod, splits.X_test, splits.y_test)

    ro_pipe = fit_production_pipeline(
        splits.roworder_X_train, splits.roworder_y_train, best, config)
    roworder_auc = auc_of(ro_pipe, splits.roworder_X_test, splits.roworder_y_test)

    print(f"\nProduction XGBoost  |  stratified test ROC-AUC: {test_auc:.4f}")
    print(f"                    |  row-order  test ROC-AUC: {roworder_auc:.4f} "
          "(arbitrary order; NOT temporal)")

    # Extract the bare artifacts the serving layer expects (TreeExplainer needs the
    # raw booster, so we save the XGBClassifier itself, not the Pipeline).
    aug = prod.named_steps["cluster"]
    cluster_scaler, kmeans, model = aug.scaler_, aug.kmeans_, prod.named_steps["clf"]

    metadata = {
        "features": FEATURES,
        "cluster_features": CLUSTER_FEATURES,
        "threshold": THRESHOLD,
        "test_auc": float(test_auc),
        "roworder_test_auc": float(roworder_auc),
        "xgb_params": best,
        "split": {
            "kind": "stratified", "test_size": config.test_size,
            "calib_size": config.calib_size, "random_state": config.random_state,
            "note": "Dataset has no date field; the row-order AUC is reported only "
                    "to show the split choice is not temporal.",
        },
        "leakage_safe": True,
        "random_state": config.random_state,
    }
    save_artifacts(cluster_scaler, kmeans, model, metadata, config.models_dir)

    # Sanity check: a reloaded model must reproduce the test AUC exactly.
    reloaded = joblib.load(os.path.join(config.models_dir, "xgb_model.joblib"))
    X_test_feat = prod.named_steps["cluster"].transform(
        prod.named_steps["impute"].transform(splits.X_test))
    reload_auc = roc_auc_score(splits.y_test, reloaded.predict_proba(X_test_feat)[:, 1])
    assert abs(reload_auc - test_auc) < 1e-9, "reloaded model must match"
    print(f"Reloaded model reproduces test AUC = {reload_auc:.4f}  [OK]")
    return metadata


def save_artifacts(cluster_scaler, kmeans, model, metadata, models_dir):
    """Serialize the scoring pipeline so app.py / API / tests load it unchanged."""
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(cluster_scaler, os.path.join(models_dir, "cluster_scaler.joblib"))
    joblib.dump(kmeans, os.path.join(models_dir, "kmeans.joblib"))
    joblib.dump(model, os.path.join(models_dir, "xgb_model.joblib"))
    joblib.dump(metadata, os.path.join(models_dir, "metadata.joblib"))
    print(f"\nSaved artifacts to {models_dir}")
    print(sorted(os.listdir(models_dir)))


# --- legacy helpers kept for stress_test.py / the notebook (pre-refactor) ----
# These reproduce the ORIGINAL (leaky, full-data) behavior and are retained only
# so existing imports keep working until stress_test is rebuilt in a later phase.
# New code should use creditrisk.pipeline instead.

def preprocess(df):
    """LEGACY: median-impute on the full frame (used by stress_test only)."""
    df = df.copy()
    for col in ("MonthlyIncome", "NumberOfDependents"):
        df[col] = df[col].fillna(df[col].median())
    return df


def add_cluster_feature(df):
    """LEGACY: fit K-Means on the full frame and attach ``cluster``."""
    from sklearn.cluster import KMeans

    df = df.copy()
    scaler = StandardScaler()
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(scaler.fit_transform(df[CLUSTER_FEATURES]))
    cluster_scaler = StandardScaler().fit(df[CLUSTER_FEATURES])
    return df, kmeans, cluster_scaler


def split_data(df):
    """LEGACY: row-order 80/20 split (used by stress_test only)."""
    X, y = df[FEATURES], df[TARGET]
    split = int(len(df) * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


if __name__ == "__main__":
    main()
