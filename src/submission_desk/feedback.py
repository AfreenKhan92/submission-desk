"""Anonymous, deterministic feedback drafts and counted class summaries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from submission_desk.assess_cs201 import QuestionBandDraft


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or (
        Path(__file__).resolve().parents[2] / "data" / "assessment.sqlite3"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_drafts (
            token TEXT PRIMARY KEY,
            lines_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_class_summary (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            lines_json TEXT NOT NULL
        )
        """
    )
    return connection


def _code_facts(draft: QuestionBandDraft) -> dict | None:
    prefix = "Code-check facts: "
    if not draft.reason.startswith(prefix):
        return None
    try:
        value = json.loads(draft.reason[len(prefix) :])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def build_feedback_lines(
    drafts: Sequence[QuestionBandDraft],
) -> tuple[str, ...]:
    """Create two or three short lines using only checked bands and code facts."""
    lines: list[str] = []
    for draft in sorted(drafts, key=lambda item: item.question_no):
        facts = _code_facts(draft)
        if facts is not None and draft.question_no == 2:
            if draft.status == "draft" and facts.get("all_tests_pass") and facts.get("in_place"):
                lines.append(
                    "Q2: Your reverse-list solution passed the empty, single-node, "
                    "and three-node checks while reusing the original nodes."
                )
            elif facts.get("in_place") is False:
                lines.append(
                    "Q2: The returned values were checked, but the original nodes "
                    "were not all reused; a professor will review this draft."
                )
            else:
                lines.append("Q2: The code checks are recorded for professor review.")
        elif facts is not None and draft.question_no == 3:
            if draft.status == "draft" and facts.get("all_tests_pass") and facts.get("uses_stack"):
                lines.append(
                    "Q3: Your bracket checker passed the balanced and unbalanced "
                    "cases using a stack."
                )
            elif facts.get("uses_stack") is False:
                lines.append(
                    "Q3: The checker did not use a detected stack; a professor "
                    "will review this draft."
                )
            else:
                lines.append("Q3: The code checks are recorded for professor review.")
        elif draft.status == "draft" and draft.quote_ok:
            lines.append(
                f"Q{draft.question_no}: The answer has a quote-verified "
                f"{draft.band} draft assessment."
            )
        else:
            lines.append(
                f"Q{draft.question_no}: This answer is held for professor review; "
                "no final mark was assigned."
            )

    unique_lines = list(dict.fromkeys(lines))
    if len(unique_lines) < 2:
        unique_lines.append(
            "These are draft notes for review, not final marks or approved feedback."
        )
    return tuple(unique_lines[:3])


def build_class_summary(
    drafts: Sequence[QuestionBandDraft], *, q1_over_limit_count: int
) -> tuple[str, ...]:
    """Count observed code/rule facts; no model-generated class trends are used."""
    not_in_place = 0
    no_stack = 0
    wrong_space_claim = 0
    unanswered = 0
    for draft in drafts:
        facts = _code_facts(draft)
        if draft.question_no == 2 and facts is not None:
            not_in_place += facts.get("in_place") is False
        elif draft.question_no == 3 and facts is not None:
            no_stack += facts.get("uses_stack") is False
        elif draft.question_no == 4 and "space claim does not match" in draft.reason:
            wrong_space_claim += 1
        if draft.band == "not_answered":
            unanswered += 1
    return (
        f"Answers not reversed in place: {not_in_place}.",
        f"Bracket answers without a detected stack: {no_stack}.",
        f"Q4 space claims that conflict with code: {wrong_space_claim}.",
        f"Q1 answers over the 200-word limit: {q1_over_limit_count}.",
        f"Explicitly unanswered questions: {unanswered}.",
    )


def save_feedback_draft(
    token: str,
    lines: Sequence[str],
    db_path: Path | None = None,
) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO feedback_drafts (token, lines_json)
            VALUES (?, ?)
            ON CONFLICT(token) DO UPDATE SET lines_json = excluded.lines_json
            """,
            (token, json.dumps(list(lines), ensure_ascii=False)),
        )


def get_feedback_draft(
    token: str, db_path: Path | None = None
) -> tuple[str, ...]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT lines_json FROM feedback_drafts WHERE token = ?", (token,)
        ).fetchone()
    return tuple(json.loads(row[0])) if row is not None else ()


def save_class_summary(
    lines: Sequence[str], db_path: Path | None = None
) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO feedback_class_summary (singleton, lines_json)
            VALUES (1, ?)
            ON CONFLICT(singleton) DO UPDATE SET lines_json = excluded.lines_json
            """,
            (json.dumps(list(lines), ensure_ascii=False),),
        )


def get_class_summary(db_path: Path | None = None) -> tuple[str, ...]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT lines_json FROM feedback_class_summary WHERE singleton = 1"
        ).fetchone()
    return tuple(json.loads(row[0])) if row is not None else ()
