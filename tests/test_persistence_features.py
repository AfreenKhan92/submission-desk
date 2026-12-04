"""Tests for stable submission indexing and the TA review queue."""

import sqlite3
from pathlib import Path

import pytest

from submission_desk import identity_store, review_queue
from submission_desk.schemas import Student
from submission_desk.submission_store import (
    make_submission_id,
    submission_count,
    upsert_submission,
)


def test_submission_id_is_stable_and_reingest_is_one_record(
    tmp_path: Path,
) -> None:
    """A replay of identical source metadata and file hashes remains one row."""
    database = tmp_path / "submissions.sqlite3"
    hashes = ["a" * 64, "b" * 64]
    first_id = make_submission_id("portal", "message-7", hashes)
    second_id = make_submission_id("portal", "message-7", hashes)

    assert first_id == second_id
    assert upsert_submission("portal", "message-7", hashes, database) == first_id
    assert upsert_submission("portal", "message-7", hashes, database) == first_id
    assert submission_count(database) == 1


def test_identity_student_upsert_does_not_duplicate_student(
    tmp_path: Path,
) -> None:
    """Re-importing a roster row updates identity details without duplication."""
    database = tmp_path / "identity.sqlite3"
    student = Student(
        student_id="S0001",
        name="Aarya Sen",
        gender="Female",
        roll="CSE/22/045",
        email="aarya@example.invalid",
    )
    identity_store.upsert_student(student, database)
    identity_store.upsert_student(student.model_copy(update={"name": "Aarya S."}), database)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT COUNT(*), name FROM students WHERE student_id = 'S0001'"
        ).fetchone()
    assert row == (1, "Aarya S.")


def test_review_queue_item_can_be_inserted_and_resolved(
    tmp_path: Path,
) -> None:
    """A queue record preserves its reason and records its human resolution."""
    database = tmp_path / "review.sqlite3"
    review_queue.add_item("submission-12", "match", "Two possible students", database)
    review_queue.resolve_item("submission-12", "ta-1", database)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            """
            SELECT item_id, kind, reason, created_at, resolved_by, resolved_at
            FROM review_queue
            """
        ).fetchone()
    assert row[:3] == ("submission-12", "match", "Two possible students")
    assert row[3]
    assert row[4] == "ta-1"
    assert row[5]

    with pytest.raises(ValueError, match="not found"):
        review_queue.resolve_item("missing", "ta-1", database)
