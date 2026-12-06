"""Minimal SQLite queue for human follow-up items."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

ReviewKind = Literal[
    "match",
    "help_question",
    "stuck",
    "scrub_check",
    "assessment_check",
    "deadline_decision",
    "model_failure",
    "fabricated_output",
    "low_confidence",
    "extension_confirm",
    "similarity_check",
]
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "review_queue.sqlite3"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the TA queue and enforce its small, fixed item-kind vocabulary."""
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    create_table_sql = """
        CREATE TABLE IF NOT EXISTS review_queue (
            item_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (
                kind IN (
                    'match', 'help_question', 'stuck', 'scrub_check',
                    'assessment_check', 'deadline_decision', 'model_failure',
                    'fabricated_output', 'low_confidence', 'extension_confirm',
                    'similarity_check'
                )
            ),
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL,
            resolved_by TEXT,
            resolved_at TEXT
        )
    """
    connection.execute(create_table_sql)
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'review_queue'"
    ).fetchone()
    if row is not None and (
        "deadline_decision" not in row[0]
        or "model_failure" not in row[0]
        or "extension_confirm" not in row[0]
        or "similarity_check" not in row[0]
    ):
        connection.execute("ALTER TABLE review_queue RENAME TO review_queue_legacy")
        connection.execute(create_table_sql.replace("IF NOT EXISTS ", ""))
        connection.execute(
            """
            INSERT INTO review_queue
                (item_id, kind, reason, created_at, resolved_by, resolved_at)
            SELECT item_id, kind, reason, created_at, resolved_by, resolved_at
            FROM review_queue_legacy
            """
        )
        connection.execute("DROP TABLE review_queue_legacy")
    return connection


def add_item(
    item_id: str,
    kind: ReviewKind,
    reason: str,
    db_path: Path | None = None,
) -> None:
    """Add an unresolved match, question, or stuck item to the TA queue."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO review_queue (item_id, kind, reason, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(item_id) DO NOTHING
            """,
            (item_id, kind, reason, datetime.now(timezone.utc).isoformat()),
        )


def resolve_item(
    item_id: str, resolved_by: str, db_path: Path | None = None
) -> None:
    """Record who resolved an item and when, rejecting unknown or resolved IDs."""
    with closing(_connect(db_path)) as connection, connection:
        cursor = connection.execute(
            """
            UPDATE review_queue
            SET resolved_by = ?, resolved_at = ?
            WHERE item_id = ? AND resolved_at IS NULL
            """,
            (resolved_by, datetime.now(timezone.utc).isoformat(), item_id),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"unresolved review item not found: {item_id}")


def require_pending_match(item_id: str, db_path: Path | None = None) -> None:
    """Ensure a human resolution applies to an existing unresolved match item."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """
            SELECT kind, resolved_at
            FROM review_queue
            WHERE item_id = ?
            """,
            (item_id,),
        ).fetchone()
    if row is None or row[0] != "match" or row[1] is not None:
        raise ValueError(f"unresolved match item not found: {item_id}")


def has_pending_deadline_decision(
    submission_id: str, db_path: Path | None = None
) -> bool:
    """Check whether this submission still needs a professor's deadline decision."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """
            SELECT 1
            FROM review_queue
            WHERE kind = 'deadline_decision'
                AND resolved_at IS NULL
                AND item_id IN (?, ?)
            LIMIT 1
            """,
            (submission_id, f"{submission_id}:deadline"),
        ).fetchone()
    return row is not None
