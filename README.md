# 🏦 Credit Default Risk Predictor

I started this project because I genuinely wanted to understand how a bank actually decides whether
to lend to someone. Not the textbook version, but the messy, end-to-end reality of it. I kept
reading about credit scoring, fairness, and "explainable AI" in lending, and I figured the only way
to really get it was to build the whole thing myself and see what the numbers told me. So I picked a
real dataset, gave myself no shortcuts, and worked through every stage I'd want a real risk team to
care about. A lot of what's here came from following my own curiosity: why a 0.20 threshold instead
of 0.50, why accuracy is a trap on imbalanced data, what a model really does when the economy turns.
This repo is the result, and honestly I learned more from the parts that didn't work the first time
than the ones that did.

What it is: an end-to-end, **explainable**, and **stress-tested** machine-learning system that
predicts retail loan default on the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)
dataset (150,000 borrowers), covering EDA all the way to a governed, deployable scoring app.

[![CI](https://github.com/paularezzonico1/credit-default-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/paularezzonico1/credit-default-risk/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![SHAP](https://img.shields.io/badge/SHAP-explainable-purple)
![Docker](https://img.shields.io/badge/Docker-multi--stage-2496ED)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Why this project stands out
- **11-stage pipeline:** EDA → segmentation → regularized baseline → model bake-off (incl. a neural
  network) → cross-validation & tuning → evaluation visuals → SHAP → LIME → stress testing → productionization.
- **Rigorous validation:** 5-fold stratified cross-validation with mean ± std, not a single lucky split.
- **Fully explainable:** SHAP drivers for every production decision (plus LIME as a notebook cross-check) — audit-ready.
- **Stress-tested:** Monte Carlo portfolio loss distributions (Gaussian copula) and scenario analysis — see the quantitative extensions below.
- **Deployable:** a Streamlit app loads serialized artifacts and returns an instant, explained score.
- **Governed:** a complete [model card](MODEL_CARD.md) documents intended use, fairness, and limitations.

---

## Results

<p align="center">
  <img src="images/confusion_matrix.png" width="48%">
  <img src="images/roc_curve.png" width="48%">
</p>

**Hold-out test ROC-AUC**

| Model | Test ROC-AUC |
|---|---|
| Decision Tree (deep) | 0.613 |
| Decision Tree (shallow) | 0.818 |
| Logistic Regression (L1/L2) | 0.801 |
| Random Forest | 0.844 |
| MLP neural network (64, 32) | 0.844 |
| XGBoost (default) | 0.864 |
| **XGBoost (tuned)** | **0.871** |

**5-fold cross-validation (mean ± std AUC):** Logistic 0.790 ± 0.004 · MLP 0.834 ± 0.003 ·
Random Forest 0.839 ± 0.005 · **XGBoost 0.858 ± 0.004**.

![Cross-validated model performance](images/cv_performance.png)

> **Note (leakage-safe rebuild).** The table above is the original notebook bake-off on a
> **row-order** hold-out. The production pipeline has since been rebuilt leakage-safe
> (stratified split; imputation and K-Means fit on training data only — see
> [`creditrisk/`](creditrisk/) and the [research report](reports/RESEARCH_REPORT.md)). On the
> stratified hold-out the tuned XGBoost scores **ROC-AUC 0.8685, bootstrap 95% CI
> [0.8604, 0.8770]** — essentially unchanged, because the leakage turned out to be immaterial.
> This dataset has **no date field**, so no temporal/out-of-time split is possible; the earlier
> "time-ordered split" was row order and is now labelled as such.

---

## Quantitative rigor (extended analysis)

A rigorous layer over the base model, emphasising defensible, reproducible findings. Full
write-up: **[reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md)**. Regenerate everything with
`make experiments` (needs `data/cs-training.csv`).

1. **Probability calibration** ([report](reports/calibration.md)) — Brier / log-loss / ECE across
   uncalibrated XGBoost, Platt, and isotonic, with calibrators fit on a disjoint validation split.
   *Finding:* the model is already well-calibrated (test ECE ≈ 0.003); post-hoc calibration does not
   help — a transparent negative result.
2. **Expected-profit decision rule** ([report](reports/profit_optimization.md)) — replaces the 0.20
   heuristic with `approve iff PD < r/(r+LGD)` over PD/LGD/EAD/margin, with sensitivity curves.
   *Finding:* the profit-optimal threshold tracks the analytic value and shifts with the margin
   (0.10 thin / 0.15 base / 0.26 high).
3. **Monte Carlo portfolio risk** ([report](reports/portfolio_simulation.md)) — independent
   Bernoulli vs one-factor Gaussian copula; EL, UL, 95%/99% VaR, Expected Shortfall; convergence
   checks. *Finding:* expected loss is flat across correlation, but 99% VaR **triples** from
   independent to ρ=0.20 — correlation drives capital, not expected loss.
4. **Bootstrap inference & robustness** ([report](reports/inference.md)) — 95% CIs on AUC and loss,
   a paired AUC-difference test, and PSI drift under simulated stress. *Finding:* XGBoost's edge over
   logistic regression is statistically robust (AUC gap +0.066, CI excludes zero).

All simulated stress results are kept explicitly separate from empirical hold-out results, and
nothing here implies regulatory compliance or fitness for live lending.

**Final model:** tuned XGBoost at threshold **0.20** (recall ≈ 51%), optimized for the lending cost
asymmetry — a missed default costs far more than a false alarm.

---

## Explainability (SHAP + LIME)
Banking regulation (SR 11-7, ECOA / Reg B) requires lenders to explain credit decisions. This project
provides two independent methods:
- **SHAP** — global beeswarm/bar importance plus per-borrower waterfall plots whose contributions
  provably sum to the prediction.
- **LIME** — a local linear surrogate as a second opinion on the same borrower.

Both agree with the logistic-regression coefficients: **past delinquency** and **revolving
utilization** dominate default risk.

<p align="center">
  <img src="images/shap_summary.png" width="55%"><br>
  <img src="images/shap_waterfall.png" width="70%">
</p>

---

## Macroeconomic Stress Testing
The leakage-safe stratified hold-out portfolio is re-scored under adverse scenarios (income falls,
utilization/debt rise, delinquencies climb). Expected loss assumes 65% LGD on a $10,000 exposure.
This is illustrative multiplier-shock analysis — a sensitivity study, not a calibrated macro model —
and complements the Monte Carlo portfolio simulation in the [research report](reports/RESEARCH_REPORT.md).

| Scenario | Mean PD | Approval @0.20 | Expected loss / loan |
|---|---|---|---|
| Baseline | 6.7% | 91.5% | $434 |
| Mild Recession | 8.0% | 89.2% | $521 |
| Severe Recession | 39.0% | 8.0% | $2,536 |

![Stress test scenarios](images/stress_test.png)

---

## Live Scoring Dashboard
`app.py` is a Streamlit app that loads the serialized model and, for any borrower, returns:
1. a **default probability** and approve / review / decline recommendation,
2. a **SHAP waterfall** explaining the score, and
3. the **top 3 risk factors** driving the decision.

```bash
streamlit run app.py
```
The app loads artifacts from `models/` and never retrains on a click.

---

## Containerized API & CI
The FastAPI scoring service is packaged to run as a container and is exercised by CI.

```bash
# Build and run the API in a container (multi-stage build, non-root, healthcheck)
docker compose up --build
# then:
open http://localhost:8000/docs          # interactive OpenAPI UI
curl http://localhost:8000/health        # {"status":"healthy", ...}
```

What ships with the service:
- **Dockerfile** — multi-stage build (deps compiled in a builder stage, slim runtime), runs as a
  non-root user, with a `HEALTHCHECK` that reports unhealthy unless the model artifacts loaded.
- **docker-compose.yml** — one-command run, with a named volume for the prediction log.
- **Structured JSON logging** — one JSON event per request on stdout (container-friendly).
- **Request-timing middleware** — measures per-request latency and returns it in the
  `X-Process-Time-Ms` header alongside a correlated `X-Request-ID`.
- **SQLite prediction-log** — every decision is written to an embedded SQLite audit trail,
  queryable via `GET /predictions/recent`.
- **GitHub Actions CI** (`.github/workflows/ci.yml`) — runs the pytest suite, then builds the
  Docker image and smoke-tests the running container on every push.

The lean container dependency set lives in `requirements-api.txt` (no notebook/Streamlit stack).

---

## Project Structure
```
credit-default-risk/
├── data/                         # cs-training.csv (download from Kaggle; git-ignored)
├── models/                       # serialized artifacts: scaler, kmeans, xgb_model, metadata
├── notebooks/
│   └── Credit Default Risk Analysis.ipynb   # full 11-phase analysis with embedded outputs
├── train_model.py                # standalone training pipeline → models/ artifacts
├── stress_test.py                # macroeconomic stress-testing script
├── app.py                        # Streamlit scoring + SHAP explanation dashboard
├── executive_summary.png         # stakeholder summary chart
├── MODEL_CARD.md                 # model governance documentation
├── requirements.txt
└── README.md
```

---

## Methodology

**Phase 1 — EDA & Statistics.** Explored 150k borrowers; median-imputed missing income/dependents;
t-tests confirmed age, delinquency, and income differ significantly between defaulters and non-defaulters.

**Phase 2 — Unsupervised Segmentation.** K-Means (k=4 via elbow) found a high-risk cluster; the
segment label became an engineered feature.

**Phase 3 — Regularized Baseline.** Logistic Regression with L1/L2 (AUC ≈ 0.80); coefficients confirm
past delinquency as the dominant signal.

**Phase 4 — Model Progression & Bias-Variance.** Decision trees → Random Forest → **MLP neural
network** → XGBoost, visualizing overfitting and how ensembling/boosting fixes it.

**Phase 5 — Evaluation & Threshold Tuning.** ROC-AUC, precision/recall, and a business-driven 0.20
threshold instead of the naive 0.50.

**Phase 6 — Cross-Validation & Tuning.** 5-fold stratified CV for robust mean ± std AUC, then
`GridSearchCV` to tune XGBoost (best: `lr=0.1, depth=3, 200 trees`).

**Phase 7 — Evaluation Visuals.** Confusion matrix (raw + normalized), ROC curve vs baseline, and
gain + permutation feature importance.

![Feature importance](images/feature_importance.png)

**Phase 8 — SHAP.** Global and local explanations via `TreeExplainer`.

**Phase 9 — LIME.** Model-agnostic local explanations and a SHAP-vs-LIME comparison.

**Phase 10 — Stress Testing.** Three macro scenarios with predicted default rate, approval rate, and
expected loss.

**Phase 11 — Productionization.** Serialize artifacts with `joblib` for the Streamlit app; verify the
reloaded model reproduces the test AUC exactly.

---

## Setup

```bash
# Clone
git clone https://github.com/paularezzonico1/credit-default-risk.git
cd credit-default-risk

# Install pinned dependencies
pip install -r requirements.txt

# Download data from Kaggle and place cs-training.csv in data/
# https://www.kaggle.com/c/GiveMeSomeCredit/data

# Regenerate the models/ artifacts — either run the standalone pipeline…
python train_model.py
# …or reproduce the full narrative analysis in the notebook
jupyter nbconvert --to notebook --execute --inplace "notebooks/Credit Default Risk Analysis.ipynb"

# (Optional) re-run the macroeconomic stress test
python stress_test.py

# Launch the scoring dashboard
streamlit run app.py
```

---

## Key Talking Points
1. **Leakage-safe validation** — a **stratified** hold-out with all preprocessing (median
   imputation, K-Means segmentation) fit on training data only. This dataset has **no
   date field**, so a chronological/out-of-time split is not possible; the earlier
   "time-ordered split" was a row-order hold-out, now reported alongside the stratified
   one only to show the choice of split is not temporal. See `reports/calibration.md`
   and `creditrisk/` for the rebuilt, leakage-safe pipeline.
2. **Why not accuracy?** — on a 93/7 target, "always predict no default" is 93% accurate and useless;
   AUC, recall, and threshold tuning are the right tools.
3. **Threshold as a business decision** — 0.20 reflects the asymmetric cost of a missed default vs a
   false alarm, not a statistical default.
4. **Explainability is non-negotiable in lending** — SHAP/LIME give an auditable reason for every
   decision, satisfying ECOA adverse-action and SR 11-7 expectations.
5. **Stress testing** — the model degrades sharply but sensibly under a severe recession, exactly the
   early-warning signal a risk committee needs.

---

## Tech Stack
`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `SHAP` · `LIME` · `matplotlib` ·
`seaborn` · `SciPy` · `Streamlit` · `Jupyter`

## License
MIT — see [LICENSE](LICENSE). Educational/demonstration project; see [MODEL_CARD.md](MODEL_CARD.md)
for intended use and limitations.

---
*Author: Paula Rezzonico*
