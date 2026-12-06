"""Conservative roll/email matching with human-reviewed name candidates."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import Collection, Literal, Sequence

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
MAX_SELF_DECLARED_CANDIDATES = 3


class Identifiers(BaseModel):
    """Evidence-backed identity hints extracted at intake."""

    raw_identifier: Field[str] | None = None
    email: Field[str] | None = None
    header_roll: Field[str] | None = None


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


def _roll_matches(
    roll_value: str | None, class_list: Sequence[Student]
) -> list[Student]:
    """Return roster students whose normalized roll matches the supplied value."""
    normalized_roll = normalize_roll(roll_value) if roll_value else None
    if normalized_roll is None:
        return []
    return [
        student
        for student in class_list
        if normalize_roll(student.roll) == normalized_roll
    ]


def _token_matches(sender_token: str, roster_token: str) -> bool:
    """Match an exact token or a single-letter initial against a roster token."""
    return sender_token == roster_token or (
        len(sender_token) == 1 and roster_token.startswith(sender_token)
    )


def _name_candidates(
    raw_value: str | None,
    class_list: Sequence[Student],
    excluded_student_ids: Collection[str] = (),
) -> list[MatchCandidate]:
    """Return strict first/last-token name candidates, excluding matched students."""
    if not raw_value or "@" in raw_value:
        return []
    sender_tokens = re.findall(r"[a-z0-9]+", raw_value.casefold())
    if not sender_tokens:
        return []
    key = _name_key(raw_value)
    excluded = set(excluded_student_ids)
    matches: list[MatchCandidate] = []
    for student in class_list:
        if student.student_id in excluded:
            continue
        roster_tokens = re.findall(r"[a-z0-9]+", student.name.casefold())
        if not roster_tokens:
            continue
        if len(sender_tokens) == 1:
            matched = roster_tokens[0] == sender_tokens[0]
        else:
            matched = (
                _token_matches(sender_tokens[0], roster_tokens[0])
                and _token_matches(sender_tokens[-1], roster_tokens[-1])
            )
        if matched:
            matches.append(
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
            )
    return sorted(
        matches,
        key=lambda candidate: (-candidate.score, candidate.student_id),
    )


def match_student(
    identifiers: Identifiers,
    class_list: Sequence[Student],
    *,
    excluded_name_student_ids: Collection[str] = (),
) -> MatchResult:
    """Resolve verified exact matches; self-declared hints produce candidates only."""
    raw_value = (
        identifiers.raw_identifier.value
        if identifiers.raw_identifier is not None
        else None
    )
    email_value = identifiers.email.value if identifiers.email is not None else None
    header_roll_value = (
        identifiers.header_roll.value
        if identifiers.header_roll is not None
        else None
    )

    header_roll_matches = _roll_matches(header_roll_value, class_list)

    if email_value:
        normalized_email = email_value.strip().casefold()
        email_matches = [
            student
            for student in class_list
            if student.email.strip().casefold() == normalized_email
        ]
        if email_matches:
            email_candidates = [
                MatchCandidate(
                    student_id=student.student_id,
                    score=1.0,
                    evidence=f"exact email match: {normalized_email}",
                )
                for student in email_matches
            ]
            email_ids = {student.student_id for student in email_matches}
            conflicting_roll = [
                student
                for student in header_roll_matches
                if student.student_id not in email_ids
            ]
            if conflicting_roll:
                conflict_candidates = [
                    MatchCandidate(
                        student_id=student.student_id,
                        score=1.0,
                        evidence=(
                            f"self-declared header roll {header_roll_value} matches "
                            f"roster roll {student.roll} (conflicts with email)"
                        ),
                    )
                    for student in conflicting_roll
                ]
                conflict_ids = ", ".join(s.student_id for s in conflicting_roll)
                email_id_list = ", ".join(s.student_id for s in email_matches)
                return MatchResult(
                    status="ambiguous",
                    candidates=[*email_candidates, *conflict_candidates],
                    method="email",
                    evidence=(
                        f"Verified email {normalized_email} ({email_id_list}) and "
                        f"self-declared header roll {header_roll_value} "
                        f"({conflict_ids}) conflict."
                    ),
                )
            return _exact_result(email_candidates, "email")

    raw_roll_matches = _roll_matches(raw_value, class_list)
    if raw_roll_matches:
        normalized_roll = normalize_roll(raw_value or "")
        candidates = [
            MatchCandidate(
                student_id=student.student_id,
                score=1.0,
                evidence=(
                    f"normalized roll {normalized_roll} matches roster roll "
                    f"{student.roll}"
                ),
            )
            for student in raw_roll_matches
        ]
        return _exact_result(candidates, "roll")

    self_declared_candidates: list[MatchCandidate] = []
    seen_ids: set[str] = set()
    for student in header_roll_matches:
        seen_ids.add(student.student_id)
        self_declared_candidates.append(
            MatchCandidate(
                student_id=student.student_id,
                score=1.0,
                evidence=(
                    f"self-declared header roll {header_roll_value} matches "
                    f"roster roll {student.roll} (candidate only)"
                ),
            )
        )
    for candidate in _name_candidates(
        raw_value, class_list, excluded_name_student_ids
    ):
        if candidate.student_id not in seen_ids:
            seen_ids.add(candidate.student_id)
            self_declared_candidates.append(candidate)

    self_declared_candidates = self_declared_candidates[
        :MAX_SELF_DECLARED_CANDIDATES
    ]

    if self_declared_candidates:
        if header_roll_matches:
            return MatchResult(
                status="ambiguous",
                candidates=self_declared_candidates,
                method="roll",
                evidence=(
                    "Self-declared header roll is candidate-only and requires "
                    "human review."
                ),
            )
        return MatchResult(
            status="ambiguous",
            candidates=self_declared_candidates,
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
    if review_queue.has_pending_deadline_decision(item_id, review_db_path):
        submission.on_time = Field[bool](
            value=None,
            evidence="deadline decision pending (professor)",
            source="review_queue",
        )
    else:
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
