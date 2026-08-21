# Fact-Check Report — credit-default-risk

**Purpose:** an honest, reference-backed audit of what this repo actually contains, so resume
bullets can be written on verified numbers only. Every headline number below was **reproduced from
the real data + serialized artifacts** on 2026-08-21 (the notebook itself ships with its outputs
stripped, so nothing here is taken on faith from stored output).

**Verification method:** re-ran `train_model.py`'s pipeline, `stress_test.py`, the serialized
`models/*.joblib`, and re-fit the notebook's model bake-off / CV from `data/cs-training.csv`. No code
or artifacts were modified.

Legend: ✅ verified exact · 🟡 true but needs qualifying · ❌ do not claim as written.

---

## 1. Dataset

- **What:** Kaggle *Give Me Some Credit* competition dataset (`data/cs-training.csv`), a **real**
  public dataset (not synthetic). Retail-consumer lending. Target `SeriousDlqin2yrs` = borrower went
  90+ days delinquent within 2 years. Source cited in `README.md:14` and `MODEL_CARD.md:49`.
- **Size (✅ verified):** **150,000 rows × 11 columns** (`wc -l` = 150,001 incl. header). Matches the
  "150,000 borrowers" claim everywhere.
- **Class balance (✅ verified):** 10,026 positives / 150,000 = **6.68%** default rate. README/model
  card say "6.7%" / "93/7" — correct.
- **Features:** 10 raw borrower features + 1 engineered `cluster` label = 11 model inputs
  (`train_model.py:44-56`).
- **Missing data:** `MonthlyIncome` and `NumberOfDependents` median-imputed (`train_model.py:102-110`).
  Card's "~20% income missing" is plausible and consistent with this dataset.
- **In-repo status:** data is **git-ignored** (`.gitignore:2`); must be downloaded from Kaggle. The
  repo ships the trained artifacts, not the raw data.
- **Vintage caveat (🟡):** it's a static ~2011 competition dataset. The model card is explicit that it
  is not fit for live production without retraining (`MODEL_CARD.md:44,133`). Don't imply it's current
  or proprietary data.

---

## 2. Models trained & benchmarked

Two surfaces exist. The **notebook** (`Credit Default Risk Analysis.ipynb`) runs the full 7-config
bake-off; the **standalone `train_model.py`** cross-validates 3 candidates and trains 1 production
model. All numbers below were **reproduced exactly**.

**Hold-out test ROC-AUC — single 80/20 split (✅ all verified):**

| Model | Claimed | Reproduced | |
|---|---|---|---|
| Decision Tree (deep) | 0.613 | 0.6134 | ✅ |
| Decision Tree (shallow) | 0.818 | 0.8177 | ✅ |
| Logistic Regression (L1/L2) | 0.801 | 0.8011 | ✅ |
| Random Forest | 0.844 | 0.8440 | ✅ |
| MLP neural network (64, 32) | 0.844 | 0.8442 | ✅ |
| XGBoost (default) | 0.864 | 0.8638 | ✅ |
| **XGBoost (tuned) — WINNER** | **0.871** | **0.8706** | ✅ |

The winning **tuned XGBoost hold-out AUC of 0.8706** is also baked into `models/metadata.joblib`
(`test_auc = 0.8706337593965804`) and reproduced by re-scoring the serialized model — this is the
single most defensible number in the project.

**5-fold cross-validated ROC-AUC (mean ± std) — (✅ all verified):**

| Model | Claimed | Reproduced |
|---|---|---|
| Logistic Regression | 0.790 ± 0.004 | 0.7904 ± 0.0037 |
| MLP (64, 32) | 0.834 ± 0.003 | 0.8338 ± 0.0032 |
| Random Forest | 0.839 ± 0.005 | 0.8393 ± 0.0050 |
| **XGBoost** | **0.858 ± 0.004** | **0.8578 ± 0.0040** |

**Winner both ways: tuned XGBoost.** Tuned hyperparameters (✅ verified from the serialized model):
`n_estimators=200, max_depth=3, learning_rate=0.1` — exactly as README (`lr=0.1, depth=3, 200 trees`)
and model card state.

**Qualifier (🟡):** the **standalone** `train_model.py` cross-validates only 3 models (Logistic,
XGBoost, MLP — `train_model.py:149-163`); Random Forest and the two Decision Trees live **only in the
notebook**. So "trained and benchmarked 7 classifiers" is true of the *project* (notebook), not of
the production script. Both framings are honest; just don't claim the deployed pipeline trains all 7.

---

## 3. Validation rigor

- **Hold-out:** time-ordered **80/20 split** — first 120,000 rows train, last 30,000 test
  (`train_model.py:132-143`). Rationale: mimic deployment / avoid look-ahead leakage.
- **Cross-validation:** **5-fold `StratifiedKFold(shuffle=True, random_state=42)`**, `scoring=roc_auc`
  (`train_model.py:146-172`). Reported as mean ± std. Tight stds (≤0.005) → stable ranking.
- **Tuning:** `GridSearchCV`, **3-fold**, 8-point grid over `n_estimators × max_depth × learning_rate`
  (`train_model.py:73-77, 175-184`).
- **Honest caveats (🟡) — the model card already discloses these, so match its tone:**
  - The "time-ordered split prevents leakage" story assumes original row order is chronological;
    **true origination dates are absent** (`MODEL_CARD.md:135`). It's a reasonable proxy, not a proven
    temporal split.
  - The CV uses `shuffle=True` over the full set, so the CV numbers themselves are **not** time-ordered
    (fine for model ranking, but don't describe CV as "leakage-free temporal validation").
  - The K-Means `cluster` feature is fit on the **full** dataset before the split, so the cluster
    assignment sees all rows. Minor, but it means the split isn't a perfectly clean train/test firewall.

---

## 4. K-Means segmentation

- **What it does:** `KMeans(k=4, n_init=10, random_state=42)` on 5 **scaled** features (utilization,
  age, income, debt ratio, 90-days-late count); the cluster label is attached as an engineered model
  feature (`train_model.py:113-129`). k=4 chosen via elbow plot in the notebook (Phase 2).
- **Is there a real high-risk segment? YES (✅ verified).** Reproduced per-cluster default rates on the
  full 150k using the **serialized** k-means:

  | Cluster | Borrowers | Default rate |
  |---|---|---|
  | 0 | 70,300 | 3.89% |
  | 1 | 79,391 | 9.00% |
  | **2 (high-risk)** | **269** | **54.65%** |
  | 3 | 40 | 5.00% |

  So the "high-risk segment" is real and stark: **~54.7% default rate**, ~8× the 6.7% base rate.
- **⚠️ Important qualifier (🟡):** that high-risk cluster is **only 269 borrowers (0.18% of the
  portfolio)**. It's a genuine, defensible finding, but if you cite "54.7% default segment" you must
  say it's a small, concentrated segment — not a large slice of the book. Also note this exact figure
  is **not currently written anywhere in the repo text** (the notebook computes it but ships with
  outputs stripped); it's reproducible, not documented. The cluster *index* (2) can renumber on re-fit;
  cite it as "the high-risk segment," not "cluster 2."

---

## 5. Threshold tuning & operating point

- **Threshold = 0.20** (`train_model.py:69`, in `metadata.joblib`), a deliberate business choice for
  lending cost asymmetry (a missed default costs more than a false alarm), not the naive 0.50.
- **Confusion matrix at 0.20 on the 30,000-loan test set (✅ all verified, reproduced exactly):**

  | | Predicted good | Predicted default |
  |---|---|---|
  | **Actual good (27,956)** | TN = 26,516 | FP = 1,440 |
  | **Actual default (2,044)** | FN = 1,000 | TP = 1,044 |

  - **Recall = 51.08%** — **1,044 of 2,044** true defaulters caught. (Card says 51.1% / 1,044 of 2,044 ✅)
  - **Precision = 42.03%** — **1,440 false alarms** among 27,956 good borrowers. (Card says 42.0% ✅)
  - **Approval rate = 91.72%** at 0.20.
  - Deliberate precision-for-recall trade, consistent with the stated loss economics.
- The deployed service adds a 3-band policy: **<0.20 APPROVE, 0.20–0.40 REVIEW, ≥0.40 DECLINE**
  (`api/model_service.py:57,71-77`).

---

## 6. Explainability

- **SHAP — fully implemented, incl. production (✅).** `shap.TreeExplainer` in the notebook (global
  beeswarm + bar over 2,000 sampled borrowers, per-borrower waterfalls) **and** live in the serving
  path: every `/predict` call returns the top-3 SHAP drivers with direction and log-odds value
  (`api/model_service.py:116,167-179`; surfaced in `app.py:113-134`).
- **LIME — implemented but notebook-only (🟡).** `lime.lime_tabular` runs in the notebook on **2
  example borrowers** (one high-risk, one low-risk; cells 33–34). **LIME is NOT in the deployed
  app/API** (`grep lime app.py api/` → none). So "SHAP + LIME explanation for **every** decision" is
  **overstated (❌)**: the live service explains every decision with **SHAP**; LIME is a notebook-level
  cross-check on two cases.
- **Model card — real and thorough (✅).** `MODEL_CARD.md` covers intended use, out-of-scope uses,
  training data, evaluation, operating point, stress test, fairness/ECOA (flags age as a prohibited
  basis), limitations, and a monitoring/retraining plan. This is genuinely strong governance work.

---

## 7. Stress testing

- **What:** re-scores the 30,000-loan hold-out portfolio under 3 scenarios by shocking income ↓,
  utilization/debt ↑ (utilization capped at 2.0), and delinquency counters ↑, then re-deriving each
  borrower's k-means segment (`stress_test.py:36-98`). Expected loss uses LGD = 0.65, EAD = $10,000.
- **Results (✅ all reproduced exactly):**

  | Scenario | Mean PD | Approval @0.20 | Expected loss / loan |
  |---|---|---|---|
  | Baseline | 6.63% | 91.72% | $430.86 |
  | Mild Recession | 8.08% | 89.07% | $524.91 |
  | Severe Recession | 44.44% | 0.40% | $2,888.67 |

  README's rounded 6.6% / 8.1% / 44.4%, 91.7% / 89.1% / 0.4%, $431 / $525 / $2,889 are all correct.
- **Qualifier (🟡):** these are **illustrative multiplier shocks**, self-described as "CCAR-style,"
  **not** a calibrated macroeconomic model — the card says so plainly (`MODEL_CARD.md:137`). Say
  "CCAR/DFAST-inspired scenario analysis," not "regulatory CCAR stress test."

---

## 8. Deployment / serving

**What's genuinely shipped and working:**
- **FastAPI microservice (✅ real).** `api/main.py` exposes `POST /predict`, `GET /health`,
  `GET /model/info`; model loaded once at startup; pydantic request validation with range + NaN/inf
  checks (`api/schemas.py`); structured 422/500 handling; **SHA-256 content-hash model versioning**
  (`api/model_service.py:62-68,127`); env-driven config (`api/config.py`).
- **Streamlit UI (✅ real), decoupled.** `app.py` is a **thin HTTP client** over the API (no model in
  the UI process); shows PD, decision, SHAP bar + top-3 factors; degrades gracefully if the API is
  down. This UI-vs-serving separation is a genuinely nice architectural touch.
- **Serialized artifacts (✅):** `cluster_scaler`, `kmeans`, `xgb_model`, `metadata` in `models/*.joblib`.
- **Reproducibility check (✅ real):** after saving, a reloaded model must reproduce the test AUC to
  within 1e-9 or the run asserts (`train_model.py:254-258`).

**What is NOT there — do not claim (❌):**
- **No container / no compose.** `app.py:40` and `api/config.py` mention `docker compose up` and a
  Postgres `database_url`, but **there is no Dockerfile, no docker-compose.yml** (`ls` → none) and the
  DB is an unused "Phase B" placeholder (`api/config.py:37-39`).
- **No hosted deployment / CI.** Nothing is deployed to a cloud or wired to CI. It runs **locally** via
  `uvicorn api.main:app` + `streamlit run app.py`.
- **Net:** it is a **real, runnable, tested local scoring microservice with a decoupled UI** — accurate
  and impressive as such. It is **not** a deployed/hosted production service. Frame it as "built a
  containerizable FastAPI scoring service" only if you don't imply it's live.

---

## 9. Testing

- **`pytest -q` → 10 passed (✅ verified just now).** Breakdown:
  - `tests/test_artifacts.py` (2): all 4 artifacts present; metadata schema + 11 features.
  - `tests/test_scoring.py` (2): production AUC > 0.85 bar; an obviously high-risk borrower breaches
    the 0.20 threshold.
  - `tests/test_api.py` (6): `/health` healthy; `/model/info` schema (AUC > 0.85, 11 features);
    valid `/predict`; high-risk borrower → REVIEW/DECLINE; missing field → 422; out-of-range → 422.
- **Coverage character:** API contract + input validation + artifact integrity + model sanity. This is
  solid, real testing.
- **Gaps (🟡):** no unit tests for `train_model.py` internals, `stress_test.py`, or the Streamlit UI;
  tests assert bounds/contracts, not exact metric values. Don't claim "full test coverage."

---

## 10. Underselling vs. over-claiming

**Impressive, currently undersold — safe to lean into:**
- **End-to-end, reproducible, verified.** Every headline number regenerates from the committed
  artifacts; the reload-AUC assertion enforces it. That's rare in a portfolio project.
- **Real software engineering, not just a notebook:** decoupled FastAPI service + thin Streamlit
  client, env-driven config, pydantic validation, SHA-256 model versioning, structured error handling,
  a passing test suite. This maps directly to the Microsoft "AI SWE Intern" role (scikit-learn ✓,
  large real-world dataset ✓, production-shaped ML ✓, **responsible-AI** via the model card/ECOA
  fairness section ✓).
- **Governance depth:** a genuine model card + a formal BRD/FRD (`docs/requirements.md`) — unusually
  mature for an individual project.
- **Correct handling of imbalance:** rejecting accuracy, tuning the threshold on cost asymmetry, and
  reporting recall/precision honestly.

**Do NOT claim (❌):**
- "LIME explanation for every decision" — LIME is a 2-case notebook cross-check; production explains
  via SHAP only.
- "Deployed / production / hosted service," "Dockerized," or "Postgres-backed" — none of that exists yet.
- "Trained 7 models in the pipeline" — the production script trains/CV's fewer; the 7-model bake-off is
  in the notebook.
- "Regulatory CCAR stress test" — it's illustrative scenario analysis, not a calibrated macro model.
- Any implication the model is production-grade lending software — the card itself forbids that use.

---

## Integrity check (one-liner)

- **Exact & safe to put on a resume:** dataset = 150,000 real borrowers, 6.7% default rate;
  **tuned-XGBoost hold-out ROC-AUC 0.87** (0.8706) and **5-fold CV 0.858 ± 0.004**, best of 7 models;
  **threshold 0.20 → recall 51% (1,044/2,044), precision 42%**; stress test PD 6.6% → 44.4% and
  approval 91.7% → 0.4% across baseline→severe; SHAP in production + a passing 10-test suite.
- **Needs qualifying:** the ~54.7% high-risk k-means segment (real but only 269 borrowers, and not
  written in the repo text); "leakage-free time split" (row order only, no real dates); "CCAR" (say
  *inspired*); "7 models" (notebook, not the production script).
- **Avoid entirely:** "LIME for every decision," "deployed/Dockerized/production service," "Postgres
  backend," and anything implying live lending use.
