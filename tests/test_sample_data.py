"""Validate generated synthetic fixtures against the public data schemas."""

import csv
import json
from pathlib import Path
from typing import Any

from submission_desk.schemas import Assignment, Student

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def read_json(path: Path) -> Any:
    """Read one UTF-8 sample JSON document."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_class_roster_and_assignment_validate_against_schemas() -> None:
    """The roster, questions, and every rubric criterion use declared schemas."""
    with (SAMPLE_DIR / "class_list.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        students = [Student.model_validate(row) for row in csv.DictReader(stream)]
    assert len(students) == 30
    assert students[0].roll == "CSE/22/045"

    assignment = Assignment.model_validate(read_json(SAMPLE_DIR / "assignment.json"))
    assert assignment.word_limit == 1500
    assert len(assignment.questions) == 4
    assert len(assignment.rubric.questions) == 4
    assert [
        len(question.criteria) for question in assignment.rubric.questions
    ] == [3, 6, 4, 3]
    for question in assignment.rubric.questions:
        for criterion in question.criteria:
            if criterion.judge == "model":
                assert criterion.description.startswith("Does the answer")
                assert 2 <= len(criterion.accepted_phrases) <= 4
            else:
                assert criterion.judge == "professor"
                assert criterion.accepted_phrases == []


def test_submission_files_and_questions_are_complete() -> None:
    """Submission fixtures and student questions remain complete and paired."""
    questions = read_json(SAMPLE_DIR / "student_questions.json")
    assert len(questions) == 8

    submissions_dir = SAMPLE_DIR / "submissions"
    text_files = sorted(submissions_dir.glob("*.txt"))
    meta_files = sorted(submissions_dir.glob("*.meta.json"))
    assert len(text_files) == 12
    assert len(meta_files) == 12
    for submission_path in text_files:
        assert submission_path.with_name(
            f"{submission_path.stem}.meta.json"
        ).is_file()

    notes = (SAMPLE_DIR / "course_notes.md").read_text(encoding="utf-8")
    assert "04 | Word limit:" in notes
