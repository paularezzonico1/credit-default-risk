"""Configuration and the canonical feature contract.

Everything downstream imports the feature lists and `ExperimentConfig` from here,
so the pipeline, the serialized artifacts, the API, and the tests never disagree
about column order or hyperparameters.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

TARGET = "SeriousDlqin2yrs"

# The 10 raw borrower features, then the engineered `cluster`. The serialized
# model expects FEATURES in exactly this order.
RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
FEATURES = [*RAW_FEATURES, "cluster"]

# Columns median-imputed (the only two with missing values in this dataset).
IMPUTE_COLUMNS = ["MonthlyIncome", "NumberOfDependents"]

# Features used for unsupervised borrower segmentation (K-Means).
CLUSTER_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "MonthlyIncome",
    "DebtRatio",
    "NumberOfTimes90DaysLate",
]


def find_project_root(markers: tuple[str, ...] = ("requirements.txt", "README.md")) -> Path:
    """Walk up from this file until a directory containing a marker is found."""
    path = Path(__file__).resolve().parent
    for _ in range(5):
        if any((path / m).exists() for m in markers):
            return path
        path = path.parent
    return Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentConfig:
    """All knobs for a reproducible experiment run.

    The split is three-way and leakage-safe: a stratified `test` hold-out, and
    within the remaining data a `fit` portion (trains the model) and a disjoint
    `calib` portion (fits probability calibrators on data the model never saw).
    A row-order hold-out is also produced for transparency, because the original
    pipeline claimed a "time-ordered" split this dataset cannot support (it has no
    date field; see the README and model card).
    """

    random_state: int = 42
    test_size: float = 0.20
    # Fraction of the non-test data reserved for calibration (disjoint from fit).
    calib_size: float = 0.25
    stratify: bool = True

    n_clusters: int = 4
    threshold: float = 0.20  # legacy operating point; Phase 2 replaces it.

    # Economics for expected-loss reporting (illustrative, not vendor figures).
    lgd: float = 0.65
    ead: float = 10_000.0

    n_cv_folds: int = 5
    calibration_bins: int = 10

    param_grid: dict = field(
        default_factory=lambda: {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [3, 4],
            "clf__learning_rate": [0.1, 0.3],
        }
    )

    @property
    def root(self) -> Path:
        return find_project_root()

    @property
    def data_path(self) -> Path:
        return self.root / "data" / "cs-training.csv"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.images_dir, self.reports_dir):
            os.makedirs(d, exist_ok=True)
