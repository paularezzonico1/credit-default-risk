# Build Summary — Software-Engineering Hardening

**Date:** 2026-08-21
**Goal:** turn the existing (excellent, but local-only) ML project into the strongest possible
*software-engineering* project for a Microsoft AI SWE intern application, without touching the model
or its metrics.

The model, its artifacts, and every reported metric are **unchanged**. All work below is
infrastructure and serving-layer engineering around the existing model. The test suite went from
**10 passing to 14 passing**, and everything below was run and verified end-to-end.

---

## What was built

### 1. Containerization (Docker)
- **`Dockerfile`** — a **multi-stage** build:
  - *builder* stage compiles/installs dependencies into an isolated virtualenv (build tools stay here
    and never reach the final image);
  - *runtime* stage is a slim `python:3.11-slim` image that copies only the venv, the `api/` package,
    and the `models/` artifacts.
  - Runs as a **non-root** user (`appuser`, uid 10001).
  - Declares a **`HEALTHCHECK`** that curls `/health` and reports unhealthy unless the service is up
    *and* the model artifacts loaded.
- **`docker-compose.yml`** — one-command run (`docker compose up --build`), publishes port 8000,
  wires the JSON-logging / SQLite env vars, and mounts a **named volume** so the prediction log
  survives restarts. Validated with `docker compose config`.
- **`requirements-api.txt`** — a **lean dependency set** for the container (drops the
  notebook/Streamlit/plotting stack the API never imports). Verified in a clean virtualenv: the API
  imports and all routes register with only these deps.
- **`.dockerignore`** — keeps the build context (and image) minimal.

> Note: the Docker daemon was not running in the build environment, so the image could not be built
> locally. Instead the container's exact dependency set was verified by installing
> `requirements-api.txt` into a **fresh virtualenv** and running the **full test suite against it
> (14 passed)**. The CI pipeline performs the real `docker build` + container smoke test on every push.

### 2. Continuous Integration (GitHub Actions)
- **`.github/workflows/ci.yml`** with two jobs:
  1. **`test`** — sets up Python 3.11, installs `requirements-api.txt` + `pytest`, runs `pytest -q`.
  2. **`docker-build`** (runs after tests pass) — builds the Docker image with buildx layer caching,
     then **starts the container and smoke-tests it**: waits for `/health` to report healthy and
     posts a real borrower to `/predict`, asserting a decision comes back.
- Triggers on every push and pull request.

### 3. Structured JSON logging + request-timing middleware
- **`api/logging_config.py`** — a `JsonFormatter` that emits **one JSON object per log line** on
  stdout (timestamp, level, logger, message, plus request-scoped extras), and a `configure_logging`
  helper. Silences uvicorn's duplicate access log so each request is logged once, consistently.
- **Timing middleware** (`api/main.py`) — assigns a UUID **request id** per request, measures
  latency with `time.perf_counter()`, returns **`X-Request-ID`** and **`X-Process-Time-Ms`** response
  headers, and logs a structured `request completed` line. The same request id is reused as the
  audit key so the log line, the HTTP response, and the SQLite row all **correlate**.

### 4. SQLite prediction-log backend (replaces the Postgres placeholder)
- **`api/prediction_log.py`** — a thread-safe, embedded **SQLite** audit trail. Every `/predict`
  writes one row (request id, timestamp, model version, PD, decision, threshold). Writes are
  best-effort (a logging failure never fails a good prediction).
- New endpoint **`GET /predictions/recent`** returns the most recent decisions, so the audit log is
  actually queryable.
- **`api/config.py`** — the unused Postgres `database_url` placeholder was **removed** and replaced
  with real, env-driven config: `CDR_DB_PATH`, `CDR_ENABLE_PREDICTION_LOG`, `CDR_LOG_LEVEL`,
  `CDR_JSON_LOGS`.

### Supporting changes
- **`requirements.txt`** — added the API/serving deps that were previously implicit
  (`fastapi`, `uvicorn`, `pydantic`, `requests`, `httpx`, `pytest`). `httpx` is pinned to `0.24.1`
  because FastAPI 0.103's `TestClient` needs the `app=` transport removed in httpx ≥ 0.28.
- **`Makefile`** — added `api`, `docker-build`, `docker-up`, `docker-down` targets.
- **`README.md`** — new "Containerized API & CI" section.
- **`tests/test_middleware_logging.py`** — 4 new tests: JSON formatter output, timing/request-id
  headers, header↔body request-id correlation, and SQLite audit-log persistence + `/predictions/recent`.
- **`.gitignore`** — ignores the runtime `*.db` prediction log.

---

## Verification (all run, all green)
- `pytest -q` in the **primary environment**: **14 passed** (10 original + 4 new).
- `pytest -q` in a **clean virtualenv built only from `requirements-api.txt`** (mirrors the CI test
  job and the container): **14 passed**.
- **Live server run** (`uvicorn api.main:app`) and exercised with curl:
  - `/health` → `{"status":"healthy",...}` with `X-Request-ID` + `X-Process-Time-Ms` headers.
  - `/predict` (high-risk borrower) → `DECLINE`, PD ≈ 0.737, correct top-3 SHAP factors; response
    `request_id` matches the `X-Request-ID` header.
  - `/predictions/recent` → returned the just-scored decision from SQLite.
  - stdout showed well-formed **JSON log lines** with correlated request ids and latencies.
- `docker compose config` → **valid**.
- **Pushed to GitHub, CI ran for real and passed green.** The GitHub Actions run for the hardening
  commit completed with conclusion **success**, meaning both jobs passed, including the
  `docker-build` job that actually **builds the Docker image and smoke-tests the running container**
  (waits for `/health`, then posts to `/predict`). So the container is verified end-to-end by CI even
  though the local Docker daemon was unavailable.
- The model, artifacts, and all metrics are **untouched** (no change to `models/`, `train_model.py`,
  or `stress_test.py`).

### Deployment: prepared, deliberately not performed
The service is **deploy-ready** but **not deployed** (a conscious choice to keep every resume claim
honest). `fly.toml` is committed for a one-command Fly.io deploy, and Hugging Face Spaces (Docker) is
a free, no-card alternative. Both build the same `Dockerfile` remotely. Until a live URL exists, the
resume says *"built and containerized ... CI-tested,"* never *"deployed."*

---

## New HONEST resume claims this unlocks

These are now literally true of the repo (previously they were **not** — see `fact_check_credit.md`
§8, which flagged "no container / no compose / no CI" as *do not claim*):

- **"Containerized a FastAPI ML scoring service with a multi-stage, non-root Docker image and a
  container healthcheck; orchestrated it with Docker Compose."**
- **"Built a GitHub Actions CI pipeline that runs the test suite and builds + smoke-tests the Docker
  image on every push."**
- **"Added structured JSON logging and request-timing middleware (per-request latency, correlated
  request IDs) to a production-shaped FastAPI service."**
- **"Implemented a SQLite-backed decision audit log with a queryable `/predictions/recent`
  endpoint."**
- **"Grew an automated test suite to 14 tests covering the API contract, input validation, model
  sanity, middleware behavior, and the persistence layer."**

### Still do NOT claim (unchanged from the fact-check)
- **"Deployed / hosted / live in production"** — the service is containerized and CI-tested, but it
  is **not** deployed to any cloud. Say *"containerized and CI-tested,"* not *"deployed."*
- **"Postgres-backed."** The backend is **SQLite** (embedded). The Postgres placeholder was removed.
- Any claim about the **model** beyond what `fact_check_credit.md` already verified — none of that
  changed here.
