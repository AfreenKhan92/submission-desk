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
    assert all(len(question.criteria) == 3 for question in assignment.rubric.questions)


def test_expected_data_covers_every_submission_and_question() -> None:
    """Ground truth includes each fixture, question, and valid note citation."""
    expected = read_json(SAMPLE_DIR / "expected.json")
    questions = read_json(SAMPLE_DIR / "student_questions.json")
    assert len(expected["submissions"]) == 12
    assert len(expected["student_questions"]) == 8
    assert len(questions) == 8
    assert sum(question["answerable"] for question in expected["student_questions"]) == 5
    assert sum(not question["answerable"] for question in expected["student_questions"]) == 3

    submissions_dir = SAMPLE_DIR / "submissions"
    expected_cases = {item["case"]: item["file"] for item in expected["submissions"]}
    for item in expected["submissions"]:
        assert (submissions_dir / item["file"]).is_file()
        assert (
            submissions_dir
            / f"{Path(item['file']).stem}.meta.json"
        ).is_file()
        assert set(item["questions_answered"]) == {"1", "2", "3", "4"}
    versions = {
        item["version"]: item["is_latest"]
        for item in expected["submissions"]
        if item["student_id"] == "S0001"
    }
    assert versions == {1: False, 2: True}
    skipped = next(
        item for item in expected["submissions"] if item["case"] == "Question 3 skipped"
    )
    assert skipped["questions_answered"]["3"] is False

    assert "Roll: CSE/22/045" in (
        submissions_dir / expected_cases["Resubmission version 1; canonical roll format"]
    ).read_text(encoding="utf-8")
    assert "Roll: 22cse45" in (
        submissions_dir
        / expected_cases[
            "Resubmission version 2; compact roll format; latest version"
        ]
    ).read_text(encoding="utf-8")

    notes = (SAMPLE_DIR / "course_notes.md").read_text(encoding="utf-8")
    for item in expected["student_questions"]:
        if item["answerable"]:
            cited_line = item["cited_line_number"]
            assert cited_line is not None
            assert f"{cited_line:02d} |" in notes.splitlines()[cited_line - 1]
        else:
            assert item["cited_line_number"] is None
