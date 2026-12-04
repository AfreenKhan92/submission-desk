"""Tests for structural separation between identity and assessment storage."""

import ast
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from submission_desk import assessment_store, identity_store
from submission_desk.schemas import BlindAnswer


def test_blind_answer_forbids_identity_fields() -> None:
    """Identity fields cannot be smuggled into assessment records."""
    with pytest.raises(ValidationError):
        BlindAnswer(
            token="anon-1",
            question_no=1,
            answer_text="answer",
            name="Student",
        )
    with pytest.raises(ValidationError):
        BlindAnswer(
            token="anon-1",
            question_no=1,
            answer_text="answer",
            gender="unknown",
        )


def test_assessment_store_has_no_identity_store_import_or_reference() -> None:
    """Assessment persistence must not depend on identity access or its path."""
    source_path = Path(assessment_store.__file__)
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    imported_modules.update(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )
    assert "submission_desk.identity_store" not in imported_modules
    assert "identity_store" not in source
    assert assessment_store.DB_PATH != identity_store.DB_PATH


def test_assessment_database_cannot_reverse_token_to_student(tmp_path: Path) -> None:
    """The assessment file stores anonymous answers, not token mappings."""
    path = tmp_path / "assessment.sqlite3"
    answer = BlindAnswer(token="anon-1", question_no=2, answer_text="response")
    assessment_store.save_answer(answer, path)

    assert assessment_store.answers_for_token("anon-1", path) == [answer]
    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(blind_answers)")
        }
    assert tables == {"blind_answers"}
    assert columns == {"token", "question_no", "answer_text"}
