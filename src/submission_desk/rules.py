"""Deterministic checks for dates, answer headings, and word limits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Sequence

from submission_desk.headings import HEADING_PATTERN, split_answer_text
from submission_desk.schemas import Field, Question

MINIMUM_ANSWER_LENGTH = 20
IMAGE_ATTACHMENT_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic"}
)
WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def _format_datetime(value: datetime) -> str:
    """Format timestamps consistently in evidence while preserving their offset."""
    return value.isoformat(sep=" ", timespec="minutes")


def check_on_time(
    received_at: datetime | None,
    deadline: datetime,
    extension_until: datetime | None,
) -> Field[bool]:
    """Compare known timestamps directly; unknown receipt time remains unknown."""
    if received_at is None:
        return Field[bool](value=None, source="received_at")

    effective_deadline = extension_until or deadline
    on_time = received_at <= effective_deadline
    if extension_until is None:
        evidence = (
            f"received {_format_datetime(received_at)} "
            f"{'<=' if on_time else '>'} deadline {_format_datetime(deadline)}, "
            "extension_until none"
        )
    else:
        evidence = (
            f"received {_format_datetime(received_at)} "
            f"{'<=' if on_time else '>'} effective extension_until "
            f"{_format_datetime(extension_until)} "
            f"(regular deadline {_format_datetime(deadline)})"
        )
    return Field[bool](value=on_time, evidence=evidence, source="rule_check")


LatenessBand = Literal["on_time", "late_10", "late_25", "not_marked"]


@dataclass(frozen=True)
class LatenessResult:
    """Deterministic lateness band and penalty derived from timestamps."""

    hours_late: float | None
    band: LatenessBand | None
    penalty_pct: int | None
    effective_deadline: datetime
    evidence: str


def compute_lateness(
    received_at: datetime | None,
    deadline: datetime,
    extension_until: datetime | None,
) -> LatenessResult:
    """Compute lateness band and penalty without guessing missing timestamps."""
    effective_deadline = extension_until or deadline
    on_time_field = check_on_time(received_at, deadline, extension_until)
    if on_time_field.value is None or received_at is None:
        return LatenessResult(
            hours_late=None,
            band=None,
            penalty_pct=None,
            effective_deadline=effective_deadline,
            evidence="received_at unknown",
        )
    if on_time_field.value is True:
        return LatenessResult(
            hours_late=0.0,
            band="on_time",
            penalty_pct=0,
            effective_deadline=effective_deadline,
            evidence=f"{on_time_field.evidence}; band=on_time; penalty=0%",
        )

    delta = received_at - effective_deadline
    hours_late = delta.total_seconds() / 3600.0
    if delta <= timedelta(hours=24):
        band: LatenessBand = "late_10"
        penalty_pct: int | None = 10
        penalty_label = "10%"
    elif delta <= timedelta(hours=72):
        band = "late_25"
        penalty_pct = 25
        penalty_label = "25%"
    else:
        band = "not_marked"
        penalty_pct = None
        penalty_label = "not_marked"

    return LatenessResult(
        hours_late=hours_late,
        band=band,
        penalty_pct=penalty_pct,
        effective_deadline=effective_deadline,
        evidence=(
            f"{on_time_field.evidence}; {hours_late:.2f}h late; "
            f"band={band}; penalty={penalty_label}"
        ),
    )


def count_words(text: str) -> int:
    """Count word-like tokens deterministically without model interpretation."""
    return len(WORD_PATTERN.findall(text))


def within_word_limit(text: str, word_limit: int) -> bool:
    """Return whether the deterministic word count does not exceed its limit."""
    return count_words(text) <= word_limit


def q1_word_count(text: str) -> int | None:
    """Count words in Q1 only using the shared heading splitter."""
    q1_text = split_answer_text(text).get(1)
    if q1_text is None:
        return None
    return count_words(q1_text)


def has_image_attachment(attachments: Sequence[str]) -> bool:
    """Return whether any extra attachment filename is an image."""
    return any(
        Path(name).suffix.lower() in IMAGE_ATTACHMENT_SUFFIXES
        for name in attachments
    )


def detect_questions_answered(
    text: str,
    questions: Sequence[Question | int],
    *,
    has_image_attachment: bool = False,
) -> dict[int, Field[bool]]:
    """Detect recognized question headings and require a minimum answer length."""
    question_numbers = [
        question if isinstance(question, int) else question.question_no
        for question in questions
    ]
    sections: dict[int, list[tuple[str, str]]] = {}
    current_number: int | None = None
    current_heading: str | None = None
    current_answer: list[str] = []
    recognized_headings: list[str] = []

    def save_current() -> None:
        if current_number is not None and current_heading is not None:
            sections.setdefault(current_number, []).append(
                (current_heading, "\n".join(current_answer))
            )

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match is not None:
            save_current()
            raw_number = match.group("q_number") or match.group("d_number")
            current_number = int(raw_number)
            current_heading = line.strip()
            current_answer = [match.group("answer").strip()]
            recognized_headings.append(current_heading)
        elif current_number is not None:
            current_answer.append(line.strip())
    save_current()

    results: dict[int, Field[bool]] = {}
    for question_no in question_numbers:
        matching_sections = sections.get(question_no, [])
        if matching_sections:
            heading, answer = next(
                (
                    (section_heading, section_answer)
                    for section_heading, section_answer in matching_sections
                    if len(re.sub(r"\s+", "", section_answer))
                    >= MINIMUM_ANSWER_LENGTH
                ),
                matching_sections[0],
            )
            has_answer = (
                len(re.sub(r"\s+", "", answer)) >= MINIMUM_ANSWER_LENGTH
            )
            results[question_no] = Field[bool](
                value=has_answer,
                evidence=heading,
                source="submission_text",
            )
        elif has_image_attachment:
            results[question_no] = Field[bool](
                value=None,
                evidence="handwritten attachment, needs human/OCR",
                source="submission_text",
            )
        elif recognized_headings:
            results[question_no] = Field[bool](
                value=False,
                evidence=(
                    f"No Q{question_no} heading; recognized heading line: "
                    f"{recognized_headings[0]}"
                ),
                source="submission_text",
            )
        else:
            results[question_no] = Field[bool](
                value=None,
                source="submission_text",
            )
    return results
