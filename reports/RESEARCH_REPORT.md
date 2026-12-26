# Quantitative credit-risk research report

A rigorous extension of the Credit Default Risk Predictor: probability calibration, an
expected-profit decision rule, Monte Carlo portfolio risk, and bootstrap inference —
built on a leakage-safe, reproducible pipeline. Every number below regenerates with
`make experiments` (needs `data/cs-training.csv` from Kaggle).

**Scope and honesty.** All modelling uses the Kaggle *Give Me Some Credit* dataset
(150,000 real retail borrowers, 6.7% default rate). Empirical results (AUC, realized
loss, calibration) are measured on a held-out test set. Portfolio-risk and
recession-stress results are **simulations** built on assumptions the data cannot
pin down (asset correlation, LGD, exposure distribution, macro shocks); they are
sensitivity studies, not forecasts or a regulatory capital model. The two are never
mixed. No result here implies regulatory compliance or fitness for live lending.

---

## 0. Audit and the leakage-safe rebuild

The original pipeline described its hold-out as a "time-ordered split that prevents
leakage." The dataset **has no date field**, so no chronological split is possible —
the split was simply the first 80% of rows. Two further leaks existed: median
imputation and the K-Means `cluster` feature were both fit on the *full* dataset
before the split.

The pipeline was rebuilt (`creditrisk/`) with a stratified split and all preprocessing
fit inside the training partition / each CV fold. **Fixing the leakage barely moved
performance** — stratified hold-out ROC-AUC **0.8685** vs. the old leaky **0.8706**;
a row-order hold-out gives **0.8708**, confirming the original split was row order,
not time. An immaterial leak is still worth removing: the claim was the problem.

---

## 1. Probability calibration

Does a predicted 20% default risk default ~20% of the time? Measured with Brier
score, log loss, and expected calibration error (ECE), comparing the uncalibrated
XGBoost against Platt scaling and isotonic regression. Calibrators were fit on a
**disjoint** validation split (never seen by the base model); metrics are on the test
split.

| Method | Brier | Log loss | ECE | ROC-AUC |
|---|---|---|---|---|
| Uncalibrated | 0.04885 | 0.17683 | 0.0033 | 0.8678 |
| Platt (sigmoid) | 0.05040 | 0.18846 | 0.0098 | 0.8678 |
| Isotonic | 0.04893 | 0.18209 | 0.0026 | 0.8673 |

**Finding (negative, reported transparently):** the uncalibrated XGBoost is already
well-calibrated (ECE ≈ 0.003); Platt makes it worse and isotonic does not improve
Brier, so **no post-hoc calibration is applied**. Details: `reports/calibration.md`,
`images/calibration_reliability.png`.

---

## 2. Financial decision optimization

The heuristic 0.20 cut-off is replaced by an economic rule: approve when expected
profit is positive, i.e. **PD < r / (r + LGD)** for interest margin r and loss given
default LGD. Realized profit, approval rate, and loss are scored against actual
defaults on the hold-out, under three margins (LGD 0.65, EAD $10,000).

| Margin | Analytic PD\* | Profit-opt threshold | Profit/app | Loss/app |
|---|---|---|---|---|
| Thin (r=8%) | 0.110 | 0.10 | $515.54 | $137.15 |
| Base (r=15%) | 0.187 | 0.15 | $1,112.13 | $182.87 |
| High (r=25%) | 0.278 | 0.26 | $1,997.70 | $241.80 |

**Finding:** the empirical optimum tracks the analytic `r/(r+LGD)` closely, so the
probabilities are decision-usable. The old 0.20 heuristic is near-optimal at the base
margin but is margin-specific and unconstrained; the profit rule earns slightly more
at materially lower realized loss and moves correctly with the margin. A portfolio
risk constraint (approved default rate ≤ 5%) is also supported. Details:
`reports/profit_optimization.md`, `images/profit_sensitivity.png`.

---

## 3. Monte Carlo portfolio credit risk

Portfolio loss distributions for 5,000 hold-out borrowers (total EAD ~$49M,
heterogeneous exposures), comparing independent Bernoulli defaults with the one-factor
Gaussian copula across correlation and recession scenarios. 20,000 draws.

| ρ (asset corr.) | Expected loss | 99% VaR | 99% ES |
|---|---|---|---|
| 0.00 (independent) | $2.04M | $2.31M | $2.35M |
| 0.05 | $2.05M | $4.11M | $4.60M |
| 0.10 | $2.06M | $5.27M | $6.09M |
| 0.20 | $2.06M | $7.24M | $8.78M |

**Finding:** expected loss is flat across correlation (it depends only on marginal
PDs), but **99% VaR more than triples** from independent to ρ=0.20, and rises to
~$11.6M under a severe recession at ρ=0.20. The lesson of portfolio credit risk:
correlation, not expected loss, drives the capital a book needs — pricing only to
expected loss badly understates tail risk. Monte Carlo convergence is verified across
simulation sizes and seeds (99% VaR converges more slowly than the mean). Details:
`reports/portfolio_simulation.md`, `images/portfolio_loss_distribution.png`.

---

## 4. Statistical inference and robustness

Bootstrap 95% confidence intervals (2,000 resamples) on the hold-out, and drift under
simulated deterioration (population stability index).

| Quantity | Estimate | 95% CI |
|---|---|---|
| XGBoost ROC-AUC | 0.8685 | [0.8604, 0.8770] |
| Logistic ROC-AUC | 0.8022 | [0.7914, 0.8131] |
| AUC gap (XGB − Logistic) | +0.0664 | [+0.0583, +0.0747] |
| Realized loss / app @ opt threshold | $182.87 | [$170.29, $194.78] |

**Finding:** XGBoost's edge over logistic regression is statistically robust — the
paired-bootstrap AUC-gap CI excludes zero, P(XGBoost better) = 100%. Under simulated
stress, predicted risk rises monotonically and the score distribution shifts materially
(major PSI) only under a severe shock, concentrated in the delinquency/utilization
features — a sensitivity, explicitly not a forecast (the data has no recession period
to validate against). Details: `reports/inference.md`.

---

## Engineering and reproducibility

- Typed, modular `creditrisk/` package (config, pipeline, calibration, economics,
  simulation, inference); experiments are config-driven via `ExperimentConfig`.
- Every stochastic step takes an explicit seed/`numpy.random.Generator`; nothing
  touches global random state.
- Preprocessing and segmentation are scikit-learn transformers re-fit inside each CV
  fold, so leakage cannot re-enter.
- 45 automated tests: mathematical-correctness (calibration metrics, profit algebra,
  copula invariants, bootstrap/PSI), deterministic-simulation, and leakage-prevention
  checks. CI runs `pytest` and a Docker smoke test on every push.

## Limitations

- Single dated competition dataset; limited external validity.
- No temporal/out-of-time validation is possible (no dates).
- Correlation, recession shifts, LGD, and the exposure distribution are assumptions,
  not estimated from data; the Gaussian copula has known thin-tail limits.
- The illustrative multiplier stress test in `stress_test.py` is superseded here by the
  Monte Carlo simulation (§3) and the PSI drift analysis (§4).
- Decision-support only, with human review; not a production lending system.
