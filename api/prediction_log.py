"""SQLite-backed audit log of scoring decisions.

Every ``/predict`` call writes one row here: the request id, the model version
that produced it, the probability, and the decision. That gives the service a
durable, queryable decision trail (exposed via ``GET /predictions/recent``)
without a separate database server. SQLite is embedded, transactional, and
ships with Python, which is exactly right for a single-service audit log.

This replaces the earlier unused Postgres ``database_url`` placeholder. A real
Postgres backend would swap this module's implementation without touching the
API surface, since the endpoints only depend on ``record`` / ``recent``.

Logging is best-effort: a write failure is logged and swallowed so an audit
hiccup never turns a good prediction into a failed HTTP request.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger("credit_risk_api.prediction_log")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id              TEXT    NOT NULL,
    created_at              TEXT    NOT NULL,
    model_version           TEXT    NOT NULL,
    probability_of_default  REAL    NOT NULL,
    decision                TEXT    NOT NULL,
    threshold               REAL    NOT NULL
);
"""

_INSERT = """
INSERT INTO predictions
    (request_id, created_at, model_version, probability_of_default, decision, threshold)
VALUES (?, ?, ?, ?, ?, ?);
"""

_SELECT_RECENT = """
SELECT request_id, created_at, model_version, probability_of_default, decision, threshold
FROM predictions
ORDER BY id DESC
LIMIT ?;
"""


class PredictionLog:
    """A thin, thread-safe SQLite writer for scoring decisions."""

    def __init__(self, db_path: Path, enabled: bool = True) -> None:
        self.db_path = Path(db_path)
        self.enabled = enabled
        self._lock = threading.Lock()
        if self.enabled:
            self.init_db()

    def _connect(self) -> sqlite3.Connection:
        # A fresh short-lived connection per call keeps this safe across the
        # threadpool that serves sync FastAPI endpoints.
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create the parent directory and the table if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(_SCHEMA)

    def record(
        self,
        *,
        request_id: str,
        model_version: str,
        probability_of_default: float,
        decision: str,
        threshold: float,
    ) -> None:
        """Persist one scoring decision (best-effort; never raises)."""
        if not self.enabled:
            return
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    _INSERT,
                    (
                        request_id,
                        datetime.now(tz=timezone.utc).isoformat(),
                        model_version,
                        float(probability_of_default),
                        decision,
                        float(threshold),
                    ),
                )
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            logger.warning("prediction log write failed: %s", exc)

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent decisions, newest first."""
        if not self.enabled:
            return []
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(_SELECT_RECENT, (int(limit),)).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            logger.warning("prediction log read failed: %s", exc)
            return []

    def count(self) -> int:
        """Total number of logged decisions (0 if disabled/unavailable)."""
        if not self.enabled:
            return 0
        try:
            with self._lock, self._connect() as conn:
                return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        except sqlite3.Error:  # pragma: no cover - defensive
            return 0
