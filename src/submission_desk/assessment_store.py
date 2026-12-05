"""SQLite access for anonymous assessment answers only."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from submission_desk.schemas import BlindAnswer

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "assessment.sqlite3"
BLIND_ANSWERS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS blind_answers (
        token TEXT NOT NULL,
        question_no INTEGER NOT NULL,
        answer_text TEXT NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('answered', 'not_answered', 'unknown', 'unreadable')
        ),
        scrub_flagged INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (token, question_no)
    )
"""


@dataclass(frozen=True)
class AssessmentCriterionRecord:
    """Anonymous, cached criterion output stored beside blind assessment data."""

    token: str
    question_no: int
    criterion_id: str
    verdict: Literal["met", "no_evidence", "unclear"] | None
    quote: str | None
    pass1: str | None
    pass2: str | None
    status: str
    reason: str | None
    answer_hash: str


def _configured_db_path() -> Path:
    """Resolve the assessment-only path without consulting identity settings."""
    return Path(os.environ.get("ASSESSMENT_DB_PATH", str(DB_PATH)))


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the separate assessment database, creating its parent directory."""
    path = db_path or _configured_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(BLIND_ANSWERS_SCHEMA)
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(blind_answers)")
    }
    if "status" not in columns:
        connection.execute(
            "ALTER TABLE blind_answers ADD COLUMN status TEXT NOT NULL DEFAULT 'answered'"
        )
    if "scrub_flagged" not in columns:
        connection.execute(
            "ALTER TABLE blind_answers "
            "ADD COLUMN scrub_flagged INTEGER NOT NULL DEFAULT 0"
        )
    table_sql = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'blind_answers'"
    ).fetchone()[0]
    if "unreadable" not in table_sql:
        with connection:
            connection.execute("ALTER TABLE blind_answers RENAME TO blind_answers_old")
            connection.execute(BLIND_ANSWERS_SCHEMA)
            connection.execute(
                """
                INSERT INTO blind_answers
                    (token, question_no, answer_text, status, scrub_flagged)
                SELECT token, question_no, answer_text, status, scrub_flagged
                FROM blind_answers_old
                """
            )
            connection.execute("DROP TABLE blind_answers_old")
    return connection


def _connect_readonly(db_path: Path | None = None) -> sqlite3.Connection:
    """Open an existing assessment database without schema writes."""
    path = (db_path or _configured_db_path()).resolve()
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def save_answer(
    answer: BlindAnswer,
    db_path: Path | None = None,
    *,
    scrub_flagged: bool = False,
) -> None:
    """Upsert one blind answer and its non-identifying review gate."""
    save_answers([(answer, scrub_flagged)], db_path)


def save_answers(
    answers: Iterable[tuple[BlindAnswer, bool]],
    db_path: Path | None = None,
) -> None:
    """Upsert answer rows without accepting or storing identity fields."""
    with closing(_connect(db_path)) as connection, connection:
        connection.executemany(
            """
            INSERT INTO blind_answers
                (token, question_no, answer_text, status, scrub_flagged)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(token, question_no) DO UPDATE SET
                answer_text = excluded.answer_text,
                status = excluded.status,
                scrub_flagged = excluded.scrub_flagged
            """,
            [
                (
                    answer.token,
                    answer.question_no,
                    answer.answer_text,
                    answer.status,
                    int(scrub_flagged),
                )
                for answer, scrub_flagged in answers
            ],
        )


def delete_token(token: str, db_path: Path | None = None) -> None:
    """Remove superseded answers when a newer version becomes the latest."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("DELETE FROM blind_answers WHERE token = ?", (token,))
        results_exist = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'assessment_results'
            """
        ).fetchone()
        if results_exist is not None:
            connection.execute(
                "DELETE FROM assessment_results WHERE token = ?", (token,)
            )


def answers_for_token(
    token: str, db_path: Path | None = None
) -> list[BlindAnswer]:
    """Read answers by anonymous token; this store cannot resolve the student."""
    with closing(_connect(db_path)) as connection, connection:
        rows = connection.execute(
            """
            SELECT token, question_no, answer_text, status
            FROM blind_answers
            WHERE token = ?
            ORDER BY question_no
            """,
            (token,),
        ).fetchall()
    return [
        BlindAnswer(
            token=row[0],
            question_no=row[1],
            answer_text=row[2],
            status=row[3],
        )
        for row in rows
    ]


def list_assessable(db_path: Path | None = None) -> list[BlindAnswer]:
    """Return only unflagged records; any flagged answer blocks its entire token."""
    with closing(_connect_readonly(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT answer.token, answer.question_no, answer.answer_text, answer.status
            FROM blind_answers AS answer
            WHERE NOT EXISTS (
                SELECT 1
                FROM blind_answers AS flagged
                WHERE flagged.token = answer.token
                    AND flagged.scrub_flagged = 1
            )
            ORDER BY answer.token, answer.question_no
            """
        ).fetchall()
    return [
        BlindAnswer(
            token=row[0],
            question_no=row[1],
            answer_text=row[2],
            status=row[3],
        )
        for row in rows
    ]


def answer_count(db_path: Path | None = None) -> int:
    """Return the number of question rows without exposing their contents."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute("SELECT COUNT(*) FROM blind_answers").fetchone()
    return int(row[0])


def _connect_results(db_path: Path | None = None) -> sqlite3.Connection:
    """Create the anonymous criterion-results table only when assessment runs."""
    path = db_path or _configured_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS assessment_results (
            token TEXT NOT NULL,
            question_no INTEGER NOT NULL,
            criterion_id TEXT NOT NULL,
            verdict TEXT,
            quote TEXT,
            pass1 TEXT,
            pass2 TEXT,
            status TEXT NOT NULL,
            reason TEXT,
            answer_hash TEXT NOT NULL,
            PRIMARY KEY (token, question_no, criterion_id, answer_hash)
        )
        """
    )
    columns = {
        row[1]: row[3]
        for row in connection.execute("PRAGMA table_info(assessment_results)")
    }
    if columns.get("verdict") == 1 or columns.get("quote") == 1:
        with connection:
            connection.execute(
                "ALTER TABLE assessment_results RENAME TO assessment_results_old"
            )
            connection.execute(
                """
                CREATE TABLE assessment_results (
                    token TEXT NOT NULL,
                    question_no INTEGER NOT NULL,
                    criterion_id TEXT NOT NULL,
                    verdict TEXT,
                    quote TEXT,
                    pass1 TEXT,
                    pass2 TEXT,
                    status TEXT NOT NULL,
                    reason TEXT,
                    answer_hash TEXT NOT NULL,
                    PRIMARY KEY (token, question_no, criterion_id, answer_hash)
                )
                """
            )
            connection.execute(
                """
                INSERT INTO assessment_results (
                    token, question_no, criterion_id, verdict, quote,
                    pass1, pass2, status, reason, answer_hash
                )
                SELECT token, question_no, criterion_id, verdict,
                       CASE WHEN verdict = 'met' THEN quote ELSE NULL END,
                       pass1, pass2, status, reason, answer_hash
                FROM assessment_results_old
                """
            )
            connection.execute("DROP TABLE assessment_results_old")
    return connection


def get_assessment_result(
    token: str,
    question_no: int,
    criterion_id: str,
    answer_hash: str,
    db_path: Path | None = None,
) -> AssessmentCriterionRecord | None:
    """Return one prior result only when its answer-content hash still matches."""
    with closing(_connect_results(db_path)) as connection:
        row = connection.execute(
            """
            SELECT token, question_no, criterion_id, verdict, quote,
                   pass1, pass2, status, reason, answer_hash
            FROM assessment_results
            WHERE token = ? AND question_no = ? AND criterion_id = ?
                AND answer_hash = ?
            """,
            (token, question_no, criterion_id, answer_hash),
        ).fetchone()
    return AssessmentCriterionRecord(*row) if row is not None else None


def save_assessment_result(
    result: AssessmentCriterionRecord,
    db_path: Path | None = None,
) -> None:
    """Upsert one anonymous criterion result under its content-addressed key."""
    with closing(_connect_results(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO assessment_results (
                token, question_no, criterion_id, verdict, quote,
                pass1, pass2, status, reason, answer_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(token, question_no, criterion_id, answer_hash)
            DO UPDATE SET
                verdict = excluded.verdict,
                quote = excluded.quote,
                pass1 = excluded.pass1,
                pass2 = excluded.pass2,
                status = excluded.status,
                reason = excluded.reason
            """,
            (
                result.token,
                result.question_no,
                result.criterion_id,
                result.verdict,
                result.quote,
                result.pass1,
                result.pass2,
                result.status,
                result.reason,
                result.answer_hash,
            ),
        )


def assessment_results_for_token(
    token: str,
    db_path: Path | None = None,
) -> list[AssessmentCriterionRecord]:
    """List anonymous criterion results in stable question/criterion order."""
    with closing(_connect_results(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT token, question_no, criterion_id, verdict, quote,
                   pass1, pass2, status, reason, answer_hash
            FROM assessment_results
            WHERE token = ?
            ORDER BY question_no, criterion_id
            """,
            (token,),
        ).fetchall()
    return [AssessmentCriterionRecord(*row) for row in rows]
