"""Export only latest, matched answers after deterministic identity scrubbing."""

from __future__ import annotations

import re
import secrets
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from submission_desk import assessment_store, identity_store, review_queue
from submission_desk.schemas import BlindAnswer, Student, Submission
from submission_desk.scrubber import RedactionTerms, build_redaction_terms, scrub
from submission_desk.states import State

ANSWER_HEADING = re.compile(
    r"^\s*(?:Q(?:uestion)?\s*(?P<q_number>\d+)|(?P<d_number>\d+)\.)"
    r"\s*(?:[:.)-]\s*)?(?P<answer>.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BlindExportResult:
    """Anonymous export details safe for the trace, not identity values."""

    token: str
    redaction_counts: dict[str, int]
    flags: tuple[str, ...]


def split_answer_text(text: str) -> dict[int, str]:
    """Split answer text by detected question headings without adding content."""
    sections: dict[int, list[str]] = {}
    current_question: int | None = None
    for line in text.splitlines():
        match = ANSWER_HEADING.match(line)
        if match is not None:
            question_number = match.group("q_number") or match.group("d_number")
            current_question = int(question_number)
            sections.setdefault(current_question, []).append(
                match.group("answer").strip()
            )
        elif current_question is not None:
            sections[current_question].append(line.strip())
    return {
        question_no: "\n".join(lines).strip()
        for question_no, lines in sections.items()
    }


def _token_for_submission(
    submission: Submission,
    student: Student,
    identity_db_path: Path | None,
) -> str:
    """Reuse the identity-side token mapping or create an opaque token once."""
    existing = identity_store.blind_export_token(
        submission.submission_id, identity_db_path
    )
    if existing is not None:
        return identity_store.save_blind_export_mapping(
            submission.submission_id,
            existing,
            student.student_id,
            identity_db_path,
        )
    return identity_store.save_blind_export_mapping(
        submission.submission_id,
        secrets.token_hex(16),
        student.student_id,
        identity_db_path,
    )


def export_to_blind_store(
    submission: Submission,
    student: Student,
    class_list: Iterable[Student],
    split_answers: Mapping[int, str],
    *,
    identity_db_path: Path | None = None,
    assessment_db_path: Path | None = None,
    review_db_path: Path | None = None,
    course_materials: Iterable[str] = (),
) -> BlindExportResult:
    """Scrub and save per-question rows only for a matched latest submission."""
    if submission.state != State.READY_TO_ASSESS:
        raise ValueError("submission is not ready to assess")
    if submission.student_id.value != student.student_id:
        raise ValueError("submission is not matched to the supplied student")
    if submission.is_latest is not True:
        raise ValueError("only the latest submission version can be exported")

    token = _token_for_submission(submission, student, identity_db_path)
    terms: RedactionTerms = build_redaction_terms(
        student, class_list, course_materials
    )
    answers: list[tuple[BlindAnswer, bool]] = []
    redaction_counts: Counter[str] = Counter()
    flags: list[str] = []

    for question_no, answer_field in sorted(submission.questions_answered.items()):
        if answer_field.value is False:
            answers.append(
                (
                    BlindAnswer(
                        token=token,
                        question_no=question_no,
                        answer_text="",
                        status="not_answered",
                    ),
                    False,
                )
            )
            continue
        if answer_field.value is None:
            answers.append(
                (
                    BlindAnswer(
                        token=token,
                        question_no=question_no,
                        answer_text="",
                        status="unknown",
                    ),
                    False,
                )
            )
            continue

        answer_text = split_answers.get(question_no)
        if answer_text is None:
            answers.append(
                (
                    BlindAnswer(
                        token=token,
                        question_no=question_no,
                        answer_text="",
                        status="unknown",
                    ),
                    True,
                )
            )
            flags.append("answer text unavailable for detected question, TA to check")
            continue

        result = scrub(answer_text, terms)
        for redaction in result.redactions:
            redaction_counts[redaction.kind] += 1
        flags.extend(result.flags)
        answers.append(
            (
                BlindAnswer(
                    token=token,
                    question_no=question_no,
                    answer_text=result.text,
                    status="answered",
                ),
                bool(result.flags),
            )
        )

    assessment_store.save_answers(answers, assessment_db_path)
    if flags:
        review_queue.add_item(
            f"{submission.submission_id}:scrub",
            "scrub_check",
            "Potential identifying text requires TA scrub review.",
            review_db_path,
        )
    return BlindExportResult(
        token=token,
        redaction_counts=dict(sorted(redaction_counts.items())),
        flags=tuple(flags),
    )
