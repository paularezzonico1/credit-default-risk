"""Leakage-safe data pipeline: loading, imputation, segmentation, and splits.

The two transformers here are plain scikit-learn estimators that learn their
statistics in ``fit`` and apply them in ``transform``. Dropped into a
``Pipeline``, they are re-fit inside every cross-validation fold, so neither the
imputation medians nor the K-Means segmentation can ever see a validation or test
row. This closes the leakage the original pipeline had, where both were fit on the
full dataset before the split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    CLUSTER_FEATURES,
    FEATURES,
    IMPUTE_COLUMNS,
    RAW_FEATURES,
    TARGET,
    ExperimentConfig,
)


def load_raw(data_path) -> pd.DataFrame:
    """Load the Give Me Some Credit CSV (first column is the borrower index)."""
    df = pd.read_csv(data_path, index_col=0)
    return df


class MedianImputer(BaseEstimator, TransformerMixin):
    """Fill configured columns with medians learned from the training fold only."""

    def __init__(self, columns: tuple[str, ...] = tuple(IMPUTE_COLUMNS)) -> None:
        # Stored verbatim (no copy/transform) so sklearn's clone() is satisfied.
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "MedianImputer":
        self.medians_ = {c: float(X[c].median()) for c in list(self.columns)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, m in self.medians_.items():
            X[c] = X[c].fillna(m)
        return X


class ClusterAugmenter(BaseEstimator, TransformerMixin):
    """Attach a K-Means ``cluster`` label, with the scaler + K-Means fit on train.

    ``transform`` returns the columns in canonical ``FEATURES`` order, so the
    downstream classifier always receives the same contract.
    """

    def __init__(
        self,
        cluster_features: tuple[str, ...] = tuple(CLUSTER_FEATURES),
        n_clusters: int = 4,
        random_state: int = 42,
    ) -> None:
        # Stored verbatim (no copy/transform) so sklearn's clone() is satisfied.
        self.cluster_features = cluster_features
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None) -> "ClusterAugmenter":
        cols = list(self.cluster_features)
        self.scaler_ = StandardScaler().fit(X[cols])
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, random_state=self.random_state, n_init=10
        ).fit(self.scaler_.transform(X[cols]))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        scaled = self.scaler_.transform(X[list(self.cluster_features)])
        X["cluster"] = self.kmeans_.predict(scaled)
        return X[FEATURES]


@dataclass
class Splits:
    """A leakage-safe three-way split plus a row-order hold-out for comparison.

    fit/calib/test are stratified random partitions; model training uses ``fit``,
    calibration uses the disjoint ``calib``, and all headline metrics use ``test``.
    ``roworder_*`` reproduce the original first-80%/last-20% split so the two
    validation strategies can be compared honestly.
    """

    X_fit: pd.DataFrame
    y_fit: pd.Series
    X_calib: pd.DataFrame
    y_calib: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    # Non-test training data (fit + calib), for cross-validation and final refits.
    X_train: pd.DataFrame
    y_train: pd.Series
    roworder_X_train: pd.DataFrame
    roworder_y_train: pd.Series
    roworder_X_test: pd.DataFrame
    roworder_y_test: pd.Series


def make_splits(df: pd.DataFrame, config: ExperimentConfig) -> Splits:
    """Build the stratified three-way split and the row-order comparison split.

    Only raw features are carried here; imputation and clustering happen inside the
    model pipeline so they are re-fit per fold / on the training partition alone.
    """
    X = df[RAW_FEATURES]
    y = df[TARGET].astype(int)
    strat = y if config.stratify else None

    # 1) Carve the stratified test hold-out.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=strat
    )
    # 2) Split the remainder into model-fit and a disjoint calibration set.
    strat_tr = y_train if config.stratify else None
    X_fit, X_calib, y_fit, y_calib = train_test_split(
        X_train, y_train, test_size=config.calib_size,
        random_state=config.random_state, stratify=strat_tr,
    )

    # Row-order hold-out (first 1-test_size rows train, last test_size test): the
    # honest version of the original "time-ordered" split on a dataset with no time.
    cut = int(len(df) * (1.0 - config.test_size))
    ro_X_train, ro_X_test = X.iloc[:cut], X.iloc[cut:]
    ro_y_train, ro_y_test = y.iloc[:cut], y.iloc[cut:]

    return Splits(
        X_fit=X_fit, y_fit=y_fit, X_calib=X_calib, y_calib=y_calib,
        X_test=X_test, y_test=y_test, X_train=X_train, y_train=y_train,
        roworder_X_train=ro_X_train, roworder_y_train=ro_y_train,
        roworder_X_test=ro_X_test, roworder_y_test=ro_y_test,
    )


def build_pipeline(estimator, config: ExperimentConfig):
    """Wrap any classifier behind leakage-safe imputation + segmentation.

    Returns an sklearn ``Pipeline`` named ``impute -> cluster -> clf`` so GridSearch
    can address classifier params as ``clf__*`` and so the preprocessing is re-fit
    inside each CV fold.
    """
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("impute", MedianImputer()),
        ("cluster", ClusterAugmenter(
            n_clusters=config.n_clusters, random_state=config.random_state)),
        ("clf", estimator),
    ])


def assert_no_missing(df: pd.DataFrame) -> None:
    """Guard used after imputation in the training script."""
    n = int(np.asarray(df.isnull().sum()).sum())
    assert n == 0, f"{n} missing values remain after imputation"
