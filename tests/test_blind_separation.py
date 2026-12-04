"""Tests for structural separation between identity and assessment storage."""

import ast
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from submission_desk import assessment_store, blind_view, identity_store
from submission_desk.schemas import BlindAnswer


def test_blind_answer_forbids_identity_fields() -> None:
    """Identity fields cannot be smuggled into assessment records."""
    with pytest.raises(ValidationError):
        BlindAnswer(
            token="anon-1",
            question_no=1,
            answer_text="answer",
            status="answered",
            name="Student",
        )
    with pytest.raises(ValidationError):
        BlindAnswer(
            token="anon-1",
            question_no=1,
            answer_text="answer",
            status="answered",
            gender="unknown",
        )
    with pytest.raises(ValidationError):
        BlindAnswer(
            token="anon-1",
            question_no=1,
            answer_text="answer",
            status="answered",
            student_id="S0001",
        )


def test_assessment_store_has_no_identity_store_import_or_reference() -> None:
    """Assessment access and the assessor view cannot import identity APIs."""
    for module in (assessment_store, blind_view):
        source_path = Path(module.__file__)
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
        imported_names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        referenced_names = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        }
        assert "submission_desk.identity_store" not in imported_modules
        assert "identity_store" not in source
        assert "Student" not in imported_names
        assert "_read_class_list" not in imported_names
        assert not {"Student", "_read_class_list", "load_class_list"} & (
            referenced_names - {"BlindAnswer"}
        )
    assert assessment_store.DB_PATH != identity_store.DB_PATH


def test_assessment_database_cannot_reverse_token_to_student(tmp_path: Path) -> None:
    """The assessment file stores anonymous answers, not token mappings."""
    path = tmp_path / "assessment.sqlite3"
    answer = BlindAnswer(
        token="anon-1",
        question_no=2,
        answer_text="response",
        status="answered",
    )
    assessment_store.save_answer(answer, path)

    assert assessment_store.answers_for_token("anon-1", path) == [answer]
    with closing(sqlite3.connect(path)) as connection:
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
    assert columns == {
        "token",
        "question_no",
        "answer_text",
        "status",
        "scrub_flagged",
    }


def test_blind_view_does_not_need_an_identity_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assessment reads succeed with an identity path that does not exist."""

    def reject_write_connection(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("assessor view must use read-only database access")

    assessment_path = tmp_path / "assessment.sqlite3"
    identity_path = tmp_path / "unavailable" / "identity.sqlite3"
    answer = BlindAnswer(
        token="anon-read",
        question_no=1,
        answer_text="A relation uses attributes.",
        status="answered",
    )
    assessment_store.save_answer(answer, assessment_path)
    monkeypatch.setenv("IDENTITY_DB_PATH", str(identity_path))
    monkeypatch.setattr(assessment_store, "_connect", reject_write_connection)

    assert blind_view.list_assessable(assessment_path) == [answer]
    assert not identity_path.exists()
