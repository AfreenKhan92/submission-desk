"""Validated assignment rubric loading and deterministic score arithmetic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_ASSIGNMENT_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "assignment.json"
)


class Criterion(BaseModel):
    """One weighted requirement used to assess a question."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    description: str
    weight: float = Field(gt=0)


class RubricQuestion(BaseModel):
    """Question prompt, maximum marks, and its weighted criteria."""

    model_config = ConfigDict(extra="forbid")

    question_no: int
    question_text: str
    max_marks: float = Field(gt=0)
    criteria: list[Criterion]


class AssessmentRubric(BaseModel):
    """The complete rubric required for marking an assignment."""

    model_config = ConfigDict(extra="forbid")

    questions: list[RubricQuestion]


class VerdictLike(Protocol):
    criterion_id: str
    verdict: str


def load_rubric(assignment_path: Path) -> AssessmentRubric:
    """Load question text, weights, and maximum marks from assignment JSON."""
    document = json.loads(Path(assignment_path).read_text(encoding="utf-8"))
    questions_by_number = {
        question["question_no"]: question for question in document["questions"]
    }
    rubric_questions = []
    for rubric_question in document["rubric"]["questions"]:
        question_no = rubric_question["question_no"]
        question = questions_by_number[question_no]
        rubric_questions.append(
            RubricQuestion(
                question_no=question_no,
                question_text=question["text"],
                max_marks=question["max_marks"],
                criteria=rubric_question["criteria"],
            )
        )
    rubric = AssessmentRubric(questions=rubric_questions)
    if not rubric.questions:
        raise ValueError("assignment rubric must contain at least one question")
    for question in rubric.questions:
        if not question.criteria:
            raise ValueError(
                f"question {question.question_no} must contain at least one criterion"
            )
        ids = [criterion.criterion_id for criterion in question.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError(
                f"question {question.question_no} has duplicate criterion IDs"
            )
    return rubric


def score_question(
    question: RubricQuestion, results: Sequence[VerdictLike]
) -> float | None:
    """Compute weighted marks, refusing to turn any unclear verdict into a mark."""
    verdicts = {result.criterion_id: result.verdict for result in results}
    expected_ids = {criterion.criterion_id for criterion in question.criteria}
    if expected_ids != verdicts.keys():
        raise ValueError("criterion results do not match the question rubric")
    if any(verdict == "unclear" for verdict in verdicts.values()):
        return None
    if any(verdict not in {"met", "not_met"} for verdict in verdicts.values()):
        raise ValueError("criterion result contains an unsupported verdict")
    total_weight = sum(criterion.weight for criterion in question.criteria)
    met_weight = sum(
        criterion.weight
        for criterion in question.criteria
        if verdicts[criterion.criterion_id] == "met"
    )
    return met_weight / total_weight * question.max_marks
