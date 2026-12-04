"""Deterministically remove identity clues before answers enter assessment storage."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Literal

from pydantic import BaseModel

from submission_desk.schemas import Student

RedactionKind = Literal["name", "roll", "email", "phone"]

DEFAULT_COURSE_TERMS = frozenset(
    {
        "atomicity",
        "attribute",
        "attributes",
        "atomic",
        "author",
        "book",
        "copy",
        "course",
        "database",
        "enrollment",
        "foreign",
        "index",
        "key",
        "model",
        "normalization",
        "primary",
        "relation",
        "relational",
        "schema",
        "sql",
        "student",
        "transaction",
        "tuple",
    }
)

WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z'-]*")
ROLL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[A-Z]{2,5}\s*[/ -]\s*\d{2}\s*[/ -]\s*\d{1,3}|"
    r"\d{2}\s*[/ -]\s*[A-Z]{2,5}\s*[/ -]\s*\d{1,3}|"
    r"\d{2}\s*[A-Z]{2,5}\s*\d{1,3}"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9.-])"
)
PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
CAPITALIZED_SEQUENCE_PATTERN = re.compile(
    r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+"
    r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*)+\b"
)
CAPITALIZED_WORD_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*\b")
SAFE_CAPITALIZED_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "each",
        "for",
        "from",
        "i",
        "if",
        "in",
        "it",
        "my",
        "on",
        "or",
        "the",
        "this",
        "to",
        "use",
        "we",
        "when",
        "name",
        "regards",
        "separate",
        "split",
    }
)
SIGNOFF_PATTERNS = (
    re.compile(
        r"(?im)^\s*(?:regards|best(?:\s+regards)?|sincerely|thanks|"
        r"submitted\s+by|name)\s*[:,]?\s*"
        r"(?P<name>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})\s*$"
    ),
    re.compile(
        r"(?im)^\s*-\s*"
        r"(?P<name>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})\s*$"
    ),
)
ROLL_FORMAT_PATTERN = re.compile(
    r"^(?:(?P<dept>[A-Za-z]{2,5})[/\s-]+(?P<year_a>\d{2})"
    r"[/\s-]+(?P<number_a>\d{1,3})|"
    r"(?P<year_b>\d{2})[/\s-]*(?P<dept_b>[A-Za-z]{2,5})"
    r"[/\s-]*(?P<number_b>\d{1,3}))$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RedactionTerms:
    """Identity strings and safe domain vocabulary kept on the intake side."""

    names: tuple[str, ...]
    rolls: tuple[str, ...]
    emails: tuple[str, ...]
    allowlist: frozenset[str]


class Redaction(BaseModel):
    """A redaction receipt that never retains the removed string."""

    kind: RedactionKind
    original_hash: str
    position: int


class ScrubResult(BaseModel):
    """Sanitized answer text, anonymous redaction receipts, and TA flags."""

    text: str
    redactions: list[Redaction]
    flags: list[str]


@dataclass(frozen=True)
class _Candidate:
    start: int
    end: int
    original: str
    kind: RedactionKind
    placeholder: str
    priority: int
    flag: bool = False


def _normalized(value: str) -> str:
    """Normalize identity text only for duplicate checks, never for output."""
    return " ".join(value.casefold().split())


def _roll_variants(raw_roll: str) -> set[str]:
    """Create common display forms so equivalent roll spellings are scrubbed."""
    variants = {raw_roll.strip()}
    match = ROLL_FORMAT_PATTERN.fullmatch(raw_roll.strip())
    if match is None:
        return variants
    department = (match.group("dept") or match.group("dept_b") or "").upper()
    year = match.group("year_a") or match.group("year_b")
    number = match.group("number_a") or match.group("number_b")
    if year is None or number is None:
        return variants
    number_padded = number.zfill(3)
    number_plain = str(int(number))
    variants.update(
        {
            f"{department}/{year}/{number_padded}",
            f"{department}/{year}/{number_plain}",
            f"{department} {year} {number_padded}",
            f"{department}-{year}-{number_padded}",
            f"{year}/{department}/{number_padded}",
            f"{year}-{department}-{number_padded}",
            f"{year} {department} {number_padded}",
            f"{year}{department}{number_plain}",
            f"{year}{department}{number_padded}",
        }
    )
    return variants


def build_redaction_terms(
    student: Student,
    class_list: Iterable[Student],
    course_materials: Iterable[str] = (),
) -> RedactionTerms:
    """Gather the student's and classmates' identity strings before assessment."""
    students = [student, *class_list]
    names: set[str] = set()
    rolls: set[str] = set()
    emails: set[str] = set()
    for roster_student in students:
        full_name = roster_student.name.strip()
        if full_name:
            names.add(full_name)
        names.update(
            part for part in WORD_PATTERN.findall(full_name) if len(part) > 1
        )
        rolls.update(_roll_variants(roster_student.roll))
        if roster_student.email.strip():
            emails.add(roster_student.email.strip())

    allowlist = set(DEFAULT_COURSE_TERMS)
    for material in course_materials:
        allowlist.update(
            token.casefold() for token in WORD_PATTERN.findall(material)
        )
    return RedactionTerms(
        names=tuple(sorted(names, key=lambda value: (-len(value), value.casefold()))),
        rolls=tuple(sorted(rolls, key=lambda value: (-len(value), value.casefold()))),
        emails=tuple(
            sorted(emails, key=lambda value: (-len(value), value.casefold()))
        ),
        allowlist=frozenset(allowlist),
    )


def _literal_pattern(value: str, kind: RedactionKind) -> re.Pattern[str]:
    """Match complete names, rolls, and email addresses without partial hits."""
    if kind == "email":
        escaped = re.escape(value)
        return re.compile(
            rf"(?<![A-Za-z0-9._%+-]){escaped}(?![A-Za-z0-9.-])",
            re.IGNORECASE,
        )
    body = r"\s+".join(re.escape(part) for part in value.split())
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def _overlaps(candidate: _Candidate, selected: list[_Candidate]) -> bool:
    """Avoid double-counting or rewriting any original character twice."""
    return any(
        candidate.start < existing.end and existing.start < candidate.end
        for existing in selected
    )


def scrub(text: str, terms: RedactionTerms) -> ScrubResult:
    """Replace known and likely identifiers; flag uncertain names for review."""
    candidates: list[_Candidate] = []
    for kind, values, placeholder in (
        ("name", terms.names, "[NAME]"),
        ("roll", terms.rolls, "[ROLL]"),
        ("email", terms.emails, "[EMAIL]"),
    ):
        for value in values:
            pattern = _literal_pattern(value, kind)
            candidates.extend(
                _Candidate(
                    start=match.start(),
                    end=match.end(),
                    original=match.group(0),
                    kind=kind,
                    placeholder=placeholder,
                    priority=0,
                )
                for match in pattern.finditer(text)
            )

    candidates.extend(
        _Candidate(
            start=match.start(),
            end=match.end(),
            original=match.group(0),
            kind="email",
            placeholder="[EMAIL]",
            priority=1,
        )
        for match in EMAIL_PATTERN.finditer(text)
    )
    candidates.extend(
        _Candidate(
            start=match.start(),
            end=match.end(),
            original=match.group(0),
            kind="roll",
            placeholder="[ROLL]",
            priority=1,
        )
        for match in ROLL_PATTERN.finditer(text)
    )
    for match in PHONE_PATTERN.finditer(text):
        if sum(character.isdigit() for character in match.group(0)) >= 10:
            candidates.append(
                _Candidate(
                    start=match.start(),
                    end=match.end(),
                    original=match.group(0),
                    kind="phone",
                    placeholder="[PHONE]",
                    priority=1,
                )
            )

    known_name_values = {_normalized(name) for name in terms.names}
    known_name_parts = {
        part.casefold()
        for name in terms.names
        for part in WORD_PATTERN.findall(name)
    }
    for pattern in SIGNOFF_PATTERNS:
        for match in pattern.finditer(text):
            name_match = match.group("name")
            known_name = _normalized(name_match) in known_name_values
            candidates.append(
                _Candidate(
                    start=match.start("name"),
                    end=match.end("name"),
                    original=name_match,
                    kind="name",
                    placeholder="[NAME]" if known_name else "[POSSIBLE_NAME]",
                    priority=2,
                    flag=not known_name,
                )
            )

    for match in CAPITALIZED_SEQUENCE_PATTERN.finditer(text):
        words = list(WORD_PATTERN.finditer(text, match.start(), match.end()))
        uncertain_words = [
            word
            for word in words
            if word.group(0).casefold() not in terms.allowlist
            and word.group(0).casefold() not in known_name_parts
        ]
        for word in uncertain_words:
            candidates.append(
                _Candidate(
                    start=word.start(),
                    end=word.end(),
                    original=word.group(0),
                    kind="name",
                    placeholder="[POSSIBLE_NAME]",
                    priority=3,
                    flag=True,
                )
            )
    for match in CAPITALIZED_WORD_PATTERN.finditer(text):
        word = match.group(0).casefold()
        if (
            word in terms.allowlist
            or word in known_name_parts
            or word in SAFE_CAPITALIZED_WORDS
        ):
            continue
        candidates.append(
            _Candidate(
                start=match.start(),
                end=match.end(),
                original=match.group(0),
                kind="name",
                placeholder="[POSSIBLE_NAME]",
                priority=3,
                flag=True,
            )
        )

    selected: list[_Candidate] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (
            item.priority,
            -(item.end - item.start),
            item.start,
        ),
    ):
        if not _overlaps(candidate, selected):
            selected.append(candidate)

    redactions = [
        Redaction(
            kind=candidate.kind,
            original_hash=hashlib.sha256(
                candidate.original.encode("utf-8")
            ).hexdigest(),
            position=candidate.start,
        )
        for candidate in sorted(selected, key=lambda item: item.start)
    ]
    scrubbed_text = text
    for candidate in sorted(selected, key=lambda item: item.start, reverse=True):
        scrubbed_text = (
            scrubbed_text[: candidate.start]
            + candidate.placeholder
            + scrubbed_text[candidate.end :]
        )
    flags = [
        "possible name, TA to check"
        for candidate in sorted(selected, key=lambda item: item.start)
        if candidate.flag
    ]
    return ScrubResult(text=scrubbed_text, redactions=redactions, flags=flags)
