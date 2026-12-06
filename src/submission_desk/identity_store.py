"""SQLite access for student identity and token mappings only."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from submission_desk.schemas import Field, Student, Submission

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "identity.sqlite3"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the identity database, creating its parent directory when needed."""
    path = db_path or Path(os.environ.get("IDENTITY_DB_PATH", str(DB_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            gender TEXT NOT NULL,
            roll TEXT NOT NULL,
            email TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS workflow_submissions (
            submission_id TEXT PRIMARY KEY,
            workflow_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS match_resolutions (
            item_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            evidence TEXT NOT NULL,
            resolved_by TEXT NOT NULL,
            resolved_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS extension_grants (
            student_id TEXT PRIMARY KEY,
            extension_until TEXT NOT NULL,
            evidence TEXT NOT NULL,
            source TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS blind_export_map (
            submission_id TEXT PRIMARY KEY,
            token TEXT NOT NULL UNIQUE,
            student_id TEXT NOT NULL REFERENCES students(student_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS token_map (
            token TEXT PRIMARY KEY,
            student_id TEXT NOT NULL UNIQUE REFERENCES students(student_id)
        )
        """
    )
    return connection


def upsert_student(student: Student, db_path: Path | None = None) -> None:
    """Insert or refresh one student without duplicating identity records."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO students (student_id, name, gender, roll, email)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                name = excluded.name,
                gender = excluded.gender,
                roll = excluded.roll,
                email = excluded.email
            """,
            (
                student.student_id,
                student.name,
                student.gender,
                student.roll,
                student.email,
            ),
        )


def add_student(student: Student, db_path: Path | None = None) -> None:
    """Retain the original insertion API while making re-imports idempotent."""
    upsert_student(student, db_path)


def map_token_to_student(
    token: str, student_id: str, db_path: Path | None = None
) -> None:
    """Store the identity-side mapping needed to resolve an anonymous token."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO token_map (token, student_id) VALUES (?, ?)
            ON CONFLICT(token) DO UPDATE SET student_id = excluded.student_id
            """,
            (token, student_id),
        )


def student_for_token(token: str, db_path: Path | None = None) -> Student | None:
    """Resolve a token using identity-side data, never assessment records."""
    with closing(_connect(db_path)) as connection, connection:
        row = connection.execute(
            """
            SELECT student_id, name, gender, roll, email
            FROM students
            WHERE student_id = (
                SELECT student_id FROM token_map WHERE token = ?
                UNION ALL
                SELECT student_id FROM blind_export_map WHERE token = ?
                LIMIT 1
            )
            """,
            (token, token),
        ).fetchone()
    if row is None:
        return None
    return Student(
        student_id=row[0],
        name=row[1],
        gender=row[2],
        roll=row[3],
        email=row[4],
    )


def get_student(student_id: str, db_path: Path | None = None) -> Student | None:
    """Fetch one roster record for validating an identity-side human match."""
    with closing(_connect(db_path)) as connection, connection:
        row = connection.execute(
            """
            SELECT student_id, name, gender, roll, email
            FROM students
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
    if row is None:
        return None
    return Student(
        student_id=row[0],
        name=row[1],
        gender=row[2],
        roll=row[3],
        email=row[4],
    )


def replace_extension_grants(
    extensions: dict[str, Field[datetime]], db_path: Path | None = None
) -> None:
    """Persist the approved extension facts needed during later human resolution."""
    rows = [
        (
            student_id,
            field.value.isoformat(),
            field.evidence,
            field.source or "extensions",
        )
        for student_id, field in extensions.items()
        if field.value is not None and field.evidence is not None
    ]
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("DELETE FROM extension_grants")
        connection.executemany(
            """
            INSERT INTO extension_grants
                (student_id, extension_until, evidence, source)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )


def get_extension_grant(
    student_id: str, db_path: Path | None = None
) -> Field[datetime] | None:
    """Fetch an approved extension without inferring one from submission content."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """
            SELECT extension_until, evidence, source
            FROM extension_grants
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
    if row is None:
        return None
    return Field[datetime](
        value=datetime.fromisoformat(row[0]),
        evidence=row[1],
        source=row[2],
    )


def blind_export_token(
    submission_id: str, db_path: Path | None = None
) -> str | None:
    """Look up an existing submission token only in the identity database."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT token FROM blind_export_map WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
    return str(row[0]) if row is not None else None


def save_blind_export_mapping(
    submission_id: str,
    token: str,
    student_id: str,
    db_path: Path | None = None,
) -> str:
    """Persist the token-to-student link on the identity side and reuse it."""
    with closing(_connect(db_path)) as connection, connection:
        existing = connection.execute(
            """
            SELECT token, student_id
            FROM blind_export_map
            WHERE submission_id = ?
            """,
            (submission_id,),
        ).fetchone()
        if existing is not None:
            if existing[1] != student_id:
                raise ValueError("submission is already mapped to a different student")
            return str(existing[0])

        connection.execute(
            """
            INSERT INTO blind_export_map (submission_id, token, student_id)
            VALUES (?, ?, ?)
            """,
            (submission_id, token, student_id),
        )
    return token


def record_match_resolution(
    item_id: str,
    student_id: str,
    evidence: str,
    resolved_by: str,
    db_path: Path | None = None,
) -> None:
    """Keep the human identity decision and its evidence in the identity database."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO match_resolutions
                (item_id, student_id, evidence, resolved_by, resolved_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                student_id = excluded.student_id,
                evidence = excluded.evidence,
                resolved_by = excluded.resolved_by,
                resolved_at = excluded.resolved_at
            """,
            (
                item_id,
                student_id,
                evidence,
                resolved_by,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def get_match_resolution(
    item_id: str, db_path: Path | None = None
) -> tuple[str, str] | None:
    """Fetch a human match decision without exposing unrelated identity data."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """
            SELECT student_id, evidence
            FROM match_resolutions
            WHERE item_id = ?
            """,
            (item_id,),
        ).fetchone()
    return (str(row[0]), str(row[1])) if row is not None else None


def save_workflow_snapshot(
    submission: Submission, db_path: Path | None = None
) -> None:
    """Persist only workflow identity fields, never answer text or answer evidence."""
    payload = {
        "submission_id": submission.submission_id,
        "student_id": submission.student_id.model_dump(mode="json"),
        "received_at": submission.received_at.model_dump(mode="json"),
        "version": submission.version,
        "is_latest": submission.is_latest,
        "on_time": submission.on_time.model_dump(mode="json"),
        "extension_until": (
            submission.extension_until.model_dump(mode="json")
            if submission.extension_until is not None
            else None
        ),
        "assignment_deadline": (
            submission.assignment_deadline.isoformat()
            if submission.assignment_deadline is not None
            else None
        ),
        "state": submission.state.value,
        "stuck_from": (
            submission.stuck_from.value if submission.stuck_from is not None else None
        ),
    }
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO workflow_submissions (submission_id, workflow_json)
            VALUES (?, ?)
            ON CONFLICT(submission_id) DO UPDATE SET
                workflow_json = excluded.workflow_json
            """,
            (submission.submission_id, json.dumps(payload, separators=(",", ":"))),
        )


def _submission_from_snapshot(payload: str) -> Submission:
    """Restore identity/state fields without reconstructing the answer payload."""
    data = json.loads(payload)
    if data["extension_until"] is not None:
        data["extension_until"] = Field[datetime].model_validate(
            data["extension_until"]
        )
    data["assignment_deadline"] = (
        datetime.fromisoformat(data["assignment_deadline"])
        if data.get("assignment_deadline") is not None
        else None
    )
    data["student_id"] = Field[str].model_validate(data["student_id"])
    data["received_at"] = Field[datetime].model_validate(data["received_at"])
    data["on_time"] = Field[bool].model_validate(data["on_time"])
    data["files"] = []
    data["questions_answered"] = {}
    return Submission.model_validate(data)


def get_workflow_submission(
    submission_id: str, db_path: Path | None = None
) -> Submission | None:
    """Load a single minimal workflow snapshot for human match resolution."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT workflow_json FROM workflow_submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
    return _submission_from_snapshot(row[0]) if row is not None else None


def list_workflow_submissions(db_path: Path | None = None) -> list[Submission]:
    """Load saved workflow snapshots for deterministic version recomputation."""
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT workflow_json FROM workflow_submissions"
        ).fetchall()
    return [_submission_from_snapshot(row[0]) for row in rows]


def token_for_student(student_id: str, db_path: Path | None = None) -> str | None:
    """Find a student's anonymous token in the identity database."""
    with closing(_connect(db_path)) as connection, connection:
        row = connection.execute(
            """
            SELECT token FROM token_map WHERE student_id = ?
            UNION ALL
            SELECT token FROM blind_export_map WHERE student_id = ?
            LIMIT 1
            """,
            (student_id, student_id),
        ).fetchone()
    return str(row[0]) if row else None
