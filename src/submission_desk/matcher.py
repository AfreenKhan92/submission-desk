"""Conservative roll/email matching with human-reviewed name candidates."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel

from submission_desk import identity_store, review_queue
from submission_desk.rules import check_on_time
from submission_desk.schemas import Field, Student, Submission
from submission_desk.states import State, transition

ROLL_PATTERNS = (
    re.compile(
        r"^\s*(?P<dept>[A-Za-z]{2,5})[\s/-]+(?P<year>\d{2})"
        r"[\s/-]+(?P<number>\d{1,3})\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?P<year>\d{2})[\s/-]*(?P<dept>[A-Za-z]{2,5})"
        r"[\s/-]*(?P<number>\d{1,3})\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?P<dept>[A-Za-z]{2,5})(?P<year>\d{2})(?P<number>\d{1,3})\s*$",
        re.IGNORECASE,
    ),
)
# Require >=2 roll digits when glued after dept+year in free text so course codes like CS201 do not match.
HEADER_ROLL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[A-Za-z]{2,5}[\s/-]+\d{2}[\s/-]+\d{1,3}|"
    r"\d{2}[\s/-]*[A-Za-z]{2,5}[\s/-]*\d{1,3}|"
    r"[A-Za-z]{2,5}\d{2}\d{2,3}"
    r")(?![A-Za-z0-9])"
)
NAME_THRESHOLD = 0.35


class Identifiers(BaseModel):
    """Evidence-backed identity hints extracted at intake."""

    raw_identifier: Field[str] | None = None
    email: Field[str] | None = None


class MatchCandidate(BaseModel):
    """One roster candidate with a deterministic score and its evidence."""

    student_id: str
    score: float
    evidence: str


class MatchResult(BaseModel):
    """A match decision which distinguishes exact links from review candidates."""

    status: Literal["matched", "ambiguous", "unknown"]
    candidates: list[MatchCandidate]
    matched_student_id: str | None = None
    method: Literal["roll", "email", "name_similarity", "none"]
    evidence: str


def normalize_roll(raw: str) -> tuple[str, str, str] | None:
    """Normalize supported roll formats using regular-expression groups only."""
    for pattern in ROLL_PATTERNS:
        match = pattern.fullmatch(raw)
        if match is not None:
            groups = match.groupdict()
            return (
                groups["dept"].upper(),
                groups["year"],
                groups["number"].zfill(3),
            )
    return None


def find_roll_in_header(
    text: str, first_n_lines: int = 5
) -> tuple[tuple[str, str, str], str] | None:
    """Scan the first non-empty lines for a roll-like token without guessing."""
    if first_n_lines <= 0:
        return None
    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    for line in non_empty_lines[:first_n_lines]:
        for match in HEADER_ROLL_PATTERN.finditer(line):
            normalized = normalize_roll(match.group(0))
            if normalized is not None:
                return normalized, line.strip()
    return None


def _name_key(value: str) -> str:
    """Create a punctuation-insensitive key only for candidate ranking."""
    return re.sub(r"[^a-z0-9]", "", value.lower())


def match_student(
    identifiers: Identifiers, class_list: Sequence[Student]
) -> MatchResult:
    """Resolve unique exact roll/email matches; names can only suggest candidates."""
    raw_value = (
        identifiers.raw_identifier.value
        if identifiers.raw_identifier is not None
        else None
    )
    email_value = identifiers.email.value if identifiers.email is not None else None

    normalized_roll = normalize_roll(raw_value) if raw_value else None
    if normalized_roll is not None:
        roll_matches = [
            student
            for student in class_list
            if normalize_roll(student.roll) == normalized_roll
        ]
        if roll_matches:
            candidates = [
                MatchCandidate(
                    student_id=student.student_id,
                    score=1.0,
                    evidence=(
                        f"normalized roll {normalized_roll} matches roster roll "
                        f"{student.roll}"
                    ),
                )
                for student in roll_matches
            ]
            return _exact_result(candidates, "roll")

    if email_value:
        normalized_email = email_value.strip().casefold()
        email_matches = [
            student
            for student in class_list
            if student.email.strip().casefold() == normalized_email
        ]
        if email_matches:
            candidates = [
                MatchCandidate(
                    student_id=student.student_id,
                    score=1.0,
                    evidence=f"exact email match: {normalized_email}",
                )
                for student in email_matches
            ]
            return _exact_result(candidates, "email")

    if raw_value and "@" not in raw_value:
        key = _name_key(raw_value)
        if key:
            ranked = sorted(
                (
                    MatchCandidate(
                        student_id=student.student_id,
                        score=SequenceMatcher(
                            None, key, _name_key(student.name)
                        ).ratio(),
                        evidence=(
                            f"name candidate similarity for {raw_value!r} "
                            f"against {student.name!r}"
                        ),
                    )
                    for student in class_list
                ),
                key=lambda candidate: (-candidate.score, candidate.student_id),
            )
            candidates = [
                candidate
                for candidate in ranked
                if candidate.score >= NAME_THRESHOLD
            ]
            if candidates:
                return MatchResult(
                    status="ambiguous",
                    candidates=candidates,
                    method="name_similarity",
                    evidence=(
                        "Name similarity is candidate-only and requires human review."
                    ),
                )

    return MatchResult(
        status="unknown",
        candidates=[],
        method="none",
        evidence="No exact roll/email or usable name candidate was found.",
    )


def _exact_result(
    candidates: list[MatchCandidate], method: Literal["roll", "email"]
) -> MatchResult:
    """Build a resolved result only when the exact identifier is unique."""
    if len(candidates) == 1:
        candidate = candidates[0]
        return MatchResult(
            status="matched",
            candidates=candidates,
            matched_student_id=candidate.student_id,
            method=method,
            evidence=candidate.evidence,
        )
    return MatchResult(
        status="ambiguous",
        candidates=candidates,
        method=method,
        evidence=f"Exact {method} identifier matched multiple roster records.",
    )


def assign_versions(submissions: Sequence[Submission]) -> None:
    """Recompute each known student's versions in receipt-time order."""
    grouped: dict[str, list[Submission]] = {}
    for submission in submissions:
        student_id = submission.student_id.value
        if student_id is not None:
            grouped.setdefault(student_id, []).append(submission)
        else:
            submission.version = None
            submission.is_latest = None

    for student_submissions in grouped.values():
        student_submissions.sort(
            key=lambda submission: (
                submission.received_at.value is None,
                submission.received_at.value or datetime.max,
                submission.submission_id,
            )
        )
        for version, submission in enumerate(student_submissions, start=1):
            submission.version = version
            submission.is_latest = version == len(student_submissions)


def resolve_match(
    item_id: str,
    student_id: str,
    resolved_by: str,
    *,
    identity_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
) -> Submission:
    """Record a TA's identity decision as evidence and advance the submission."""
    submission = identity_store.get_workflow_submission(
        item_id, identity_db_path
    )
    if submission is None or submission.state != State.NEEDS_MATCHING:
        raise ValueError(f"submission is not awaiting match resolution: {item_id}")
    student = identity_store.get_student(student_id, identity_db_path)
    if student is None:
        raise ValueError(f"student is not present in the identity roster: {student_id}")
    if submission.assignment_deadline is None:
        raise ValueError(
            f"assignment deadline is unavailable for submission: {item_id}"
        )
    evidence = (
        f"Human match resolution: {resolved_by} selected roster student "
        f"{student.student_id} ({student.name})."
    )
    review_queue.require_pending_match(item_id, review_db_path)
    identity_store.record_match_resolution(
        item_id=item_id,
        student_id=student.student_id,
        evidence=evidence,
        resolved_by=resolved_by,
        db_path=identity_db_path,
    )
    submission.student_id = Field[str](
        value=student.student_id,
        evidence=evidence,
        source="human_review",
    )
    submission.extension_until = identity_store.get_extension_grant(
        student.student_id, identity_db_path
    )
    submission.on_time = check_on_time(
        submission.received_at.value,
        submission.assignment_deadline,
        (
            submission.extension_until.value
            if submission.extension_until is not None
            else None
        ),
    )
    transition(
        submission,
        State.READY_TO_ASSESS,
        actor="human",
        reason=evidence,
        audit_db_path=audit_db_path,
    )
    review_queue.resolve_item(item_id, resolved_by, review_db_path)
    identity_store.save_workflow_snapshot(submission, identity_db_path)
    persisted_submissions = {
        saved.submission_id: saved
        for saved in identity_store.list_workflow_submissions(identity_db_path)
    }
    assign_versions(list(persisted_submissions.values()))
    for saved in persisted_submissions.values():
        identity_store.save_workflow_snapshot(saved, identity_db_path)
    return persisted_submissions[item_id]
