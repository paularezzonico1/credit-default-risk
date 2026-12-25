"""Leakage-prevention and determinism tests for the data pipeline.

The project's central claim is that no test information leaks into preprocessing or
segmentation. These tests enforce that directly, plus the reproducibility the whole
platform depends on.
"""

import numpy as np
import pandas as pd

from creditrisk.config import FEATURES, RAW_FEATURES, TARGET, ExperimentConfig
from creditrisk.pipeline import ClusterAugmenter, MedianImputer, make_splits


def _synthetic_df(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """A small frame with the real column names, for fast offline tests."""
    rng = np.random.default_rng(seed)
    data = {c: rng.random(n) for c in RAW_FEATURES}
    data["age"] = rng.integers(21, 80, size=n).astype(float)
    data["MonthlyIncome"] = rng.random(n) * 10000
    data[TARGET] = rng.integers(0, 2, size=n)
    return pd.DataFrame(data)


def test_median_imputer_uses_fit_statistics_only():
    """Imputed values come from the FIT frame's median, never the transform frame."""
    train = pd.DataFrame({"MonthlyIncome": [10.0, 20.0, 30.0],
                          "NumberOfDependents": [0.0, 1.0, 2.0]})
    imp = MedianImputer().fit(train)  # medians: income=20, deps=1
    test = pd.DataFrame({"MonthlyIncome": [np.nan, 1000.0],
                         "NumberOfDependents": [np.nan, 5.0]})
    out = imp.transform(test)
    assert out["MonthlyIncome"].iloc[0] == 20.0   # train median, not test's 1000
    assert out["NumberOfDependents"].iloc[0] == 1.0
    assert imp.medians_ == {"MonthlyIncome": 20.0, "NumberOfDependents": 1.0}


def test_cluster_augmenter_is_deterministic_and_keeps_contract():
    df = _synthetic_df()
    a = ClusterAugmenter(random_state=42).fit(df)
    b = ClusterAugmenter(random_state=42).fit(df)
    out_a = a.transform(df)
    out_b = b.transform(df)
    # Same seed -> identical segmentation.
    assert np.array_equal(out_a["cluster"].to_numpy(), out_b["cluster"].to_numpy())
    # Transform returns exactly the canonical feature contract, in order.
    assert list(out_a.columns) == FEATURES


def test_make_splits_are_disjoint_and_cover_all():
    df = _synthetic_df(n=5000)
    config = ExperimentConfig()
    s = make_splits(df, config)
    fit_idx = set(s.X_fit.index)
    calib_idx = set(s.X_calib.index)
    test_idx = set(s.X_test.index)
    # The three stratified partitions are mutually disjoint...
    assert fit_idx.isdisjoint(calib_idx)
    assert fit_idx.isdisjoint(test_idx)
    assert calib_idx.isdisjoint(test_idx)
    # ...and together account for every borrower exactly once.
    assert len(fit_idx | calib_idx | test_idx) == len(df)
    # fit + calib == the non-test training set.
    assert fit_idx | calib_idx == set(s.X_train.index)


def test_make_splits_are_reproducible():
    df = _synthetic_df(n=5000)
    config = ExperimentConfig()
    s1 = make_splits(df, config)
    s2 = make_splits(df, config)
    assert list(s1.X_test.index) == list(s2.X_test.index)
    assert list(s1.X_fit.index) == list(s2.X_fit.index)


def test_stratified_split_preserves_class_balance():
    df = _synthetic_df(n=5000)
    config = ExperimentConfig()
    s = make_splits(df, config)
    base_rate = df[TARGET].mean()
    # Stratification keeps the default rate close across partitions.
    assert abs(s.y_test.mean() - base_rate) < 0.03
    assert abs(s.y_fit.mean() - base_rate) < 0.03
