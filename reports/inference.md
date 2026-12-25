# Inference finding — numbers with uncertainty, and honest stress labels

**Workstream 4.** Every headline number gets a bootstrap confidence interval, and simulated stress is kept clearly separate from empirical results.

## Empirical (hold-out test set), 2,000-resample 95% CI

| Quantity | Estimate | 95% CI |
|---|---|---|
| XGBoost ROC-AUC | 0.8685 | [0.8604, 0.8770] |
| Logistic ROC-AUC | 0.8022 | [0.7914, 0.8131] |
| AUC gap (XGB − Logistic) | +0.0664 | [+0.0583, +0.0747] |
| Realized loss / app @ opt threshold 0.15 | $182.87 | [$170.29, $194.78] |

The AUC gap's CI excludes zero and P(XGBoost better) = 100.0%, so XGBoost's edge over logistic regression is **statistically robust**, not noise. The paired bootstrap (same resampled borrowers score both models) is the right test because the two scores are correlated.

## Simulated economic deterioration (NOT empirical)

Inputs are shocked (income down, utilization/debt up, delinquency up) and re-scored. These are **hypothetical sensitivities, not observed defaults** — the dataset has no recession period to validate against. Drift is measured with the population stability index (PSI: <0.1 minor, 0.1–0.25 moderate, >0.25 major).

Baseline mean predicted PD: 6.68%.

| Scenario | Mean PD | PD-score PSI | Top drifting features (PSI) |
|---|---|---|---|
| mild recession | 8.01% | 0.009 | RevolvingUtilizationOfUnsecuredLines 0.03, DebtRatio 0.01, age 0.00 |
| severe recession | 39.02% | 11.249 | NumberOfTime30-59DaysPastDueNotWorse 13.02, RevolvingUtilizationOfUnsecuredLines 0.07, DebtRatio 0.06 |

Predicted risk rises monotonically with severity and the score distribution shifts materially under a severe shock, concentrated in the stressed features — a sensitivity result to reason about, explicitly not a forecast.

_Regenerate: `python experiments/run_inference.py`._
