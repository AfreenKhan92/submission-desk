"""Idempotent submission identifiers and minimal intake-record persistence."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Sequence

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "submissions.sqlite3"


def make_submission_id(
    source: str, source_message_id: str, file_sha256s: Sequence[str]
) -> str:
    """Hash canonical intake identifiers so replayed files get the same ID."""
    payload = json.dumps(
        [source, source_message_id, list(file_sha256s)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the small submission index used to deduplicate intake replays."""
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS submissions (
            submission_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            source_message_id TEXT NOT NULL,
            file_sha256s TEXT NOT NULL
        )
        """
    )
    return connection


def upsert_submission(
    source: str,
    source_message_id: str,
    file_sha256s: Sequence[str],
    db_path: Path | None = None,
) -> str:
    """Insert or refresh one intake record and return its stable identifier."""
    submission_id = make_submission_id(source, source_message_id, file_sha256s)
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO submissions
                (submission_id, source, source_message_id, file_sha256s)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(submission_id) DO UPDATE SET
                source = excluded.source,
                source_message_id = excluded.source_message_id,
                file_sha256s = excluded.file_sha256s
            """,
            (
                submission_id,
                source,
                source_message_id,
                json.dumps(list(file_sha256s), separators=(",", ":")),
            ),
        )
    return submission_id


def submission_count(db_path: Path | None = None) -> int:
    """Return the number of unique intake records for deduplication checks."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute("SELECT COUNT(*) FROM submissions").fetchone()
    return int(row[0])
