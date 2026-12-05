"""Validated assignment rubric loading and deterministic score arithmetic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_ASSIGNMENT_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "assignment.json"
)


class Criterion(BaseModel):
    """One weighted requirement used to assess a question."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    description: str
    weight: float = Field(gt=0)
    judge: Literal["model", "professor"] = "model"
    accepted_phrases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def model_criteria_have_phrase_hints(self) -> Criterion:
        if self.judge == "model" and not 2 <= len(self.accepted_phrases) <= 4:
            raise ValueError("model criteria need 2 to 4 accepted phrase hints")
        if any(not phrase.strip() for phrase in self.accepted_phrases):
            raise ValueError("accepted phrase hints must not be empty")
        return self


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
    verdict: str | None


@dataclass(frozen=True)
class DraftQuestionResult:
    """Confirmed rubric weight and criteria that still need review."""

    confirmed_points: float
    available_points: float
    open_criteria: tuple[str, ...]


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
        if not any(criterion.judge == "model" for criterion in question.criteria):
            raise ValueError(
                f"question {question.question_no} needs a model-judged criterion"
            )
        ids = [criterion.criterion_id for criterion in question.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError(
                f"question {question.question_no} has duplicate criterion IDs"
            )
    return rubric


def summarize_question(
    question: RubricQuestion, results: Sequence[VerdictLike]
) -> DraftQuestionResult:
    """Report confirmed criterion weight without calculating a final mark."""
    verdicts = {result.criterion_id: result.verdict for result in results}
    expected_ids = {criterion.criterion_id for criterion in question.criteria}
    if expected_ids != verdicts.keys():
        raise ValueError("criterion results do not match the question rubric")
    automatic = [
        criterion for criterion in question.criteria if criterion.judge == "model"
    ]
    if not automatic:
        raise ValueError("criterion result contains an unsupported verdict")
    confirmed_points = sum(
        criterion.weight
        for criterion in automatic
        if verdicts[criterion.criterion_id] == "met"
    )
    open_criteria = tuple(
        criterion.criterion_id
        for criterion in question.criteria
        if criterion.judge == "professor"
        or verdicts[criterion.criterion_id] != "met"
    )
    return DraftQuestionResult(
        confirmed_points=confirmed_points,
        available_points=sum(criterion.weight for criterion in automatic),
        open_criteria=open_criteria,
    )
