"""creditrisk: typed, leakage-safe, config-driven components for the credit
default-risk platform.

This package is the rigorous core that `train_model.py`, `stress_test.py`, the
experiments, and the test-suite build on. Every stochastic step takes an explicit
seed from `ExperimentConfig`, and all preprocessing (imputation, segmentation,
calibration) is fit on training data only so no test information leaks in.
"""

from __future__ import annotations

from .config import (
    CLUSTER_FEATURES,
    FEATURES,
    RAW_FEATURES,
    TARGET,
    ExperimentConfig,
)

__all__ = [
    "CLUSTER_FEATURES",
    "FEATURES",
    "RAW_FEATURES",
    "TARGET",
    "ExperimentConfig",
]
