"""Typed data structures for submissions and assessment."""

from __future__ import annotations

from datetime import datetime
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field as PydanticField, model_validator

from submission_desk.states import State

T = TypeVar("T")


class Field(BaseModel, Generic[T]):
    """Represent an extracted fact without guessing when evidence is absent."""

    value: T | None = None
    evidence: str | None = None
    source: str | None = None

    @model_validator(mode="after")
    def evidence_is_required_for_known_values(self) -> Field[T]:
        """Reject extracted values that cannot be traced to evidence."""
        if self.value is not None and (
            self.evidence is None or not self.evidence.strip()
        ):
            raise ValueError("evidence must be a non-empty string when value is known")
        return self


class FileRef(BaseModel):
    """Identify an ingested file and its original source."""

    path: str
    original_filename: str
    source: Literal["portal", "email", "whatsapp", "photo"]
    sha256: str


class Student(BaseModel):
    """Identity data kept exclusively in the identity store."""

    student_id: str
    name: str
    gender: str
    roll: str
    email: str


class Question(BaseModel):
    """An assignment question and its maximum score."""

    question_no: int
    text: str
    max_marks: float


class RubricCriterion(BaseModel):
    """One criterion used to assess a question."""

    criterion_id: str
    description: str
    weight: float
    judge: Literal["model", "professor"] = "model"
    accepted_phrases: list[str] = PydanticField(default_factory=list)


class QuestionRubric(BaseModel):
    """Criteria applicable to one question."""

    question_no: int
    criteria: list[RubricCriterion]


class Rubric(BaseModel):
    """Question-specific assessment criteria."""

    questions: list[QuestionRubric]


class Assignment(BaseModel):
    """Assignment instructions and rubric."""

    assignment_id: str
    title: str
    deadline: datetime
    questions: list[Question]
    word_limit: int
    rubric: Rubric


class Submission(BaseModel):
    """Submission state without embedding a student's identity details."""

    submission_id: str
    student_id: Field[str]
    received_at: Field[datetime]
    files: list[FileRef]
    questions_answered: dict[int, Field[bool]]
    version: int | None = None
    is_latest: bool | None = None
    on_time: Field[bool]
    extension_until: Field[datetime] | None
    assignment_deadline: datetime | None = None
    state: State
    stuck_from: State | None = None
    source: Field[Literal["portal", "email", "whatsapp", "photo"]] | None = None
    source_message_id: str | None = None
    raw_identifier: Field[str] | None = None
    email: Field[str] | None = None
    header_roll: Field[str] | None = None
    extracted_text: str | None = None
    low_confidence: bool = False
    ocr_confidence: Field[float] | None = None
    attachments: list[str] = PydanticField(default_factory=list)
    flags: list[str] = PydanticField(default_factory=list)

    @model_validator(mode="after")
    def stuck_origin_matches_state(self) -> Submission:
        """Keep stuck recovery bound to the exact state that failed."""
        if self.state == State.STUCK and self.stuck_from is None:
            raise ValueError("stuck submissions must record their originating state")
        if self.state == State.STUCK and self.stuck_from in {
            State.STUCK,
            State.FEEDBACK_SENT,
        }:
            raise ValueError("stuck_from must be a non-terminal, non-stuck state")
        if self.state != State.STUCK and self.stuck_from is not None:
            raise ValueError("only stuck submissions may record stuck_from")
        return self


class BlindAnswer(BaseModel):
    """Assessment-only answer record with identity fields structurally excluded."""

    model_config = ConfigDict(extra="forbid")

    token: str
    question_no: int
    answer_text: str
    status: Literal["answered", "not_answered", "unknown", "unreadable"]
