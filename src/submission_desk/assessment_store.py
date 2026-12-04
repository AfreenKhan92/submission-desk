"""SQLite access for anonymous assessment answers only."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from submission_desk.schemas import BlindAnswer

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "assessment.sqlite3"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the separate assessment database, creating its parent directory."""
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS blind_answers (
            token TEXT NOT NULL,
            question_no INTEGER NOT NULL,
            answer_text TEXT NOT NULL,
            PRIMARY KEY (token, question_no)
        )
        """
    )
    return connection


def save_answer(answer: BlindAnswer, db_path: Path | None = None) -> None:
    """Persist an answer without accepting or storing identity fields."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO blind_answers (token, question_no, answer_text)
            VALUES (?, ?, ?)
            """,
            (answer.token, answer.question_no, answer.answer_text),
        )


def answers_for_token(
    token: str, db_path: Path | None = None
) -> list[BlindAnswer]:
    """Read answers by anonymous token; this store cannot resolve the student."""
    with closing(_connect(db_path)) as connection, connection:
        rows = connection.execute(
            """
            SELECT token, question_no, answer_text
            FROM blind_answers
            WHERE token = ?
            ORDER BY question_no
            """,
            (token,),
        ).fetchall()
    return [
        BlindAnswer(token=row[0], question_no=row[1], answer_text=row[2])
        for row in rows
    ]
