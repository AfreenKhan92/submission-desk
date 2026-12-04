"""Append-only SQLite audit records for queue state transitions."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_AUDIT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "audit.sqlite3"
)


def log_transition(
    submission_id: str,
    actor: str,
    from_state: str,
    to_state: str,
    reason: str,
    db_path: Path | None = None,
) -> None:
    """Append a transition record so workflow decisions remain reviewable."""
    path = db_path or DEFAULT_AUDIT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS audit_log_no_update
            BEFORE UPDATE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit log is append-only');
            END
            """
        )
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
            BEFORE DELETE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit log is append-only');
            END
            """
        )
        connection.execute(
            """
            INSERT INTO audit_log
                (submission_id, actor, timestamp, from_state, to_state, reason)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                submission_id,
                actor,
                datetime.now(timezone.utc).isoformat(),
                from_state,
                to_state,
                reason,
            ),
        )
