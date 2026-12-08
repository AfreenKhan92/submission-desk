import csv
from pathlib import Path

import pytest

from submission_desk.help_agent import (
    _citation_supports,
    answer_question,
    number_course_notes,
)

ROOT = Path(__file__).resolve().parents[1]
CS201_PACK = ROOT / "data" / "cs201"


@pytest.fixture
def numbered_notes(tmp_path: Path) -> dict[int, str]:
    rules = (CS201_PACK / "course" / "course_rules.md").read_text(
        encoding="utf-8"
    )
    unit_notes = (CS201_PACK / "course" / "course_notes_unit3.md").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "course_notes.md"
    path.write_text(f"{rules}\n{unit_notes}", encoding="utf-8")
    return number_course_notes(path)


def _must_not_call_model(*_args, **_kwargs):
    raise AssertionError("deterministic topic routing should not call the model")


def test_all_eight_sample_help_questions_route_to_expected_lines(
    numbered_notes: dict[int, str], tmp_path: Path
) -> None:
    with (CS201_PACK / "student_questions.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        questions = list(csv.DictReader(stream))
    outcomes = {
        row["question_id"]: answer_question(
            row["question_id"],
            row["question"],
            numbered_notes,
            ask_fn=_must_not_call_model,
            review_db_path=tmp_path / "review.sqlite3",
        )
        for row in questions
    }

    assert "200-word limit" in outcomes["SQ1"].answer_or_route
    assert "All four questions are compulsory" in outcomes["SQ2"].answer_or_route
    assert "Python 3" in outcomes["SQ3"].answer_or_route
    assert "zero for that question" in outcomes["SQ3"].answer_or_route
    assert "10%" in outcomes["SQ4"].answer_or_route
    assert outcomes["SQ5"].cited_lines == (19,)
    assert "Questions 1 and 4 only" in outcomes["SQ5"].answer_or_route
    assert "must be typed" in outcomes["SQ5"].answer_or_route
    assert outcomes["SQ6"].route == "TA"
    assert "amortised O(1)" in outcomes["SQ7"].answer_or_route
    assert "allocating a larger block and copying" in outcomes["SQ7"].answer_or_route
    assert outcomes["SQ8"].route == "declined"
    assert outcomes["SQ8"].cited_lines == (27,)


@pytest.mark.parametrize(
    ("question", "expected_route"),
    [
        ("Can I request an extension?", "answered"),
        ("May I discuss ideas with a classmate?", "answered"),
        ("Who is the dean?", "TA"),
        ("What is my final grade?", "TA"),
        ("Can I get a scholarship?", "TA"),
    ],
)
def test_new_help_questions_use_router_or_ta_fallback(
    question: str,
    expected_route: str,
    numbered_notes: dict[int, str],
    tmp_path: Path,
) -> None:
    outcome = answer_question(
        "new-question",
        question,
        numbered_notes,
        ask_fn=_must_not_call_model,
        review_db_path=tmp_path / "review.sqlite3",
    )

    assert outcome.route == expected_route


def test_citation_support_requires_terms_and_numbers_to_be_grounded() -> None:
    assert _citation_supports(
        "A Python list append is amortised O(1).",
        "A Python list works as a stack: append pushes. Both are amortised O(1).",
    )
    assert not _citation_supports(
        "The penalty is 15%.",
        "Late penalty: up to 24 hours late, 10%.",
    )
