# Calibration finding — do the predicted probabilities mean what they say?

**Workstream 1.** ROC-AUC measures ranking; it says nothing about whether a
predicted 20% default risk defaults ~20% of the time. Lending economics (expected loss, pricing) need the probabilities themselves to be right.

## Method (leakage-controlled)

- Base XGBoost trained on the **fit** split (90,000 rows).
- Platt (sigmoid) and isotonic calibrators fit on the disjoint **calib** split (30,000 rows the base model never saw).
- All metrics on the untouched **test** split (30,000 rows).
- Metrics: Brier score, log loss, expected calibration error (10 bins).

## Result (hold-out test set)

| Method | Brier | Log loss | ECE | ROC-AUC |
|---|---|---|---|---|
| Uncalibrated | 0.04885 | 0.17683 | 0.0033 | 0.8678 |
| Platt (sigmoid) | 0.05040 | 0.18846 | 0.0098 | 0.8678 |
| Isotonic | 0.04893 | 0.18209 | 0.0026 | 0.8673 |

**The uncalibrated XGBoost is already well-calibrated** (ECE 0.0033, Brier 0.04885), and neither Platt scaling nor isotonic regression lowers its Brier score on held-out data — Platt makes it worse. This is a transparent negative result: XGBoost trained with a log-loss objective tends to emit calibrated probabilities here, so **post-hoc calibration is not warranted** for this model and dataset.

ROC-AUC is essentially unchanged across methods, as expected: Platt and isotonic are monotonic, so they re-map probabilities without re-ordering borrowers — calibration can only affect the *probabilities*, never the *ranking*.

See `images/calibration_reliability.png` for the reliability diagram.

No calibrator is serialized, because the uncalibrated model wins; the serving path keeps emitting the raw XGBoost probability.

_Regenerate: `python experiments/run_calibration.py`._
