"""Tests for the timing middleware, JSON logging, and SQLite prediction log."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from api.logging_config import JsonFormatter
from api.main import app, prediction_log, service

# Load artifacts explicitly (startup events only fire inside a `with` block).
if not service.is_loaded and service.artifacts_present():
    service.load()

client = TestClient(app)

VALID_BORROWER = {
    "revolving_utilization": 0.15,
    "age": 45,
    "num_30_59_days_late": 0,
    "debt_ratio": 0.37,
    "monthly_income": 5400,
    "num_open_credit_lines": 8,
    "num_90_days_late": 0,
    "num_real_estate_loans": 1,
    "num_60_89_days_late": 0,
    "num_dependents": 0,
}

artifacts_required = pytest.mark.skipif(
    not service.artifacts_present(),
    reason="model artifacts not present; run train_model.py",
)


def test_json_formatter_emits_valid_json_with_extras():
    record = logging.LogRecord(
        name="credit_risk_api", level=logging.INFO, pathname=__file__, lineno=1,
        msg="request completed", args=(), exc_info=None,
    )
    record.request_id = "abc-123"
    record.latency_ms = 12.5
    record.status_code = 200

    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "request completed"
    assert payload["level"] == "INFO"
    assert payload["request_id"] == "abc-123"
    assert payload["latency_ms"] == 12.5
    assert payload["status_code"] == 200
    assert "timestamp" in payload


def test_response_carries_timing_and_request_id_headers():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers["X-Request-ID"]
    latency = float(r.headers["X-Process-Time-Ms"])
    assert latency >= 0.0


@artifacts_required
def test_predict_correlates_header_and_body_request_id():
    r = client.post("/predict", json=VALID_BORROWER)
    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == r.json()["request_id"]


@artifacts_required
def test_prediction_is_written_to_sqlite_audit_log():
    before = prediction_log.count()
    r = client.post("/predict", json=VALID_BORROWER)
    request_id = r.json()["request_id"]

    assert prediction_log.count() == before + 1
    recent = client.get("/predictions/recent", params={"limit": 5}).json()
    assert recent["count"] >= 1
    ids = [row["request_id"] for row in recent["predictions"]]
    assert request_id in ids
    top = recent["predictions"][0]
    assert top["request_id"] == request_id
    assert top["decision"] in {"APPROVE", "REVIEW", "DECLINE"}
    assert 0.0 <= top["probability_of_default"] <= 1.0
