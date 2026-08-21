"""Structured JSON logging for the scoring service.

Every log line is emitted as a single JSON object on stdout, which is what a
container platform (Docker, Kubernetes, a log shipper) expects: one event per
line, machine-parseable, no multi-line prose. Request-scoped fields
(``request_id``, ``latency_ms``, ...) are attached via ``logging`` extras so
they land as first-class keys instead of being buried in the message string.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

# Extra fields the middleware/endpoints may attach to a log record. Anything set
# to a non-None value is promoted to a top-level key in the JSON payload.
_EXTRA_FIELDS = (
    "request_id",
    "method",
    "path",
    "status_code",
    "latency_ms",
    "client",
    "decision",
    "model_version",
)


class JsonFormatter(logging.Formatter):
    """Render a log record as a compact single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    """Install a single stdout handler on the root logger.

    Idempotent: clears existing handlers so repeated calls (tests, reloads)
    don't stack duplicate output. When ``json_logs`` is False, falls back to a
    human-readable formatter for local development.
    """
    root = logging.getLogger()
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
    root.addHandler(handler)
    root.setLevel(level.upper())

    # uvicorn installs its own access-log handler; silence it so requests are
    # logged once, by our JSON timing middleware, in a consistent shape.
    for name in ("uvicorn.access",):
        access = logging.getLogger(name)
        access.handlers.clear()
        access.propagate = False
