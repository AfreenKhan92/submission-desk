"""SQLite access for student identity and token mappings only."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from submission_desk.schemas import Student

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "identity.sqlite3"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the identity database, creating its parent directory when needed."""
    path = db_path or DB_PATH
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
            SELECT s.student_id, s.name, s.gender, s.roll, s.email
            FROM students AS s
            JOIN token_map AS m ON m.student_id = s.student_id
            WHERE m.token = ?
            """,
            (token,),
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


def token_for_student(student_id: str, db_path: Path | None = None) -> str | None:
    """Find a student's anonymous token in the identity database."""
    with closing(_connect(db_path)) as connection, connection:
        row = connection.execute(
            "SELECT token FROM token_map WHERE student_id = ?", (student_id,)
        ).fetchone()
    return str(row[0]) if row else None
