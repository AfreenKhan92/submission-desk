"""Submission intake with evidence-backed metadata and conservative OCR handling."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from submission_desk.matcher import find_roll_in_header, normalize_roll
from submission_desk.schemas import Assignment, Field, FileRef, Submission
from submission_desk.states import State
from submission_desk.submission_store import make_submission_id

Source = Literal["portal", "email", "whatsapp", "photo"]
EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
ROLL_LINE_PATTERN = re.compile(
    r"^\s*Roll(?:\s*(?:No\.?|Number))?\s*:\s*(?P<roll>.+?)\s*$",
    re.IGNORECASE,
)
SENDER_PATTERN = re.compile(
    r"(?:sender(?:\s+display\s+name)?|from)\s*:\s*([^;<]+)",
    re.IGNORECASE,
)


def submission_path_for_meta(meta_path: Path) -> Path:
    """Resolve the uniquely paired payload without interpreting its contents."""
    suffix = ".meta.json"
    if not meta_path.name.endswith(suffix):
        raise ValueError(f"metadata path must end with {suffix}: {meta_path}")
    base = meta_path.name[: -len(suffix)]
    direct_path = meta_path.with_name(base)
    if direct_path.is_file():
        return direct_path
    candidates = [
        path
        for path in meta_path.parent.iterdir()
        if path.is_file() and path.stem == base
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one payload paired with metadata: {meta_path}"
        )
    return candidates[0]


def _question_numbers(meta_path: Path) -> list[int]:
    """Load question identifiers from the nearest adjacent assignment file."""
    for parent in meta_path.resolve().parents:
        assignment_path = parent / "assignment.json"
        if assignment_path.is_file():
            assignment = Assignment.model_validate_json(
                assignment_path.read_text(encoding="utf-8")
            )
            return [question.question_no for question in assignment.questions]
    return []


def _raw_identifier(
    text: str, header: str, email: str | None
) -> Field[str] | None:
    """Prefer a roll quoted in the body, otherwise preserve the sender evidence."""
    for line in text.splitlines():
        match = ROLL_LINE_PATTERN.fullmatch(line)
        if match is not None and normalize_roll(match.group("roll")) is not None:
            roll = match.group("roll")
            return Field[str](
                value=roll,
                evidence=line.strip(),
                source="submission_text",
            )
    if email is not None:
        return Field[str](value=email, evidence=header, source="sender_header")
    sender_match = SENDER_PATTERN.search(header)
    if sender_match is not None:
        sender = sender_match.group(1).strip()
        return Field[str](value=sender, evidence=header, source="sender_header")
    if header.strip():
        return Field[str](
            value=header.strip(), evidence=header, source="sender_header"
        )
    return None


def _received_at(meta: dict[str, object]) -> Field[datetime]:
    """Parse a receipt timestamp while retaining the exact metadata evidence."""
    raw_value = meta.get("received_at")
    if not isinstance(raw_value, str) or not raw_value.strip():
        return Field[datetime](value=None, source="meta.json")
    try:
        value = datetime.fromisoformat(raw_value)
    except ValueError:
        return Field[datetime](
            value=None,
            evidence=raw_value,
            source="meta.json:received_at",
        )
    return Field[datetime](
        value=value,
        evidence=raw_value,
        source="meta.json:received_at",
    )


def _ocr_confidence(
    source: Source, meta: dict[str, object]
) -> Field[float] | None:
    """Preserve OCR confidence and its metadata evidence when it is available."""
    if source != "photo":
        return None
    raw_confidence = meta.get("ocr_confidence")
    if isinstance(raw_confidence, bool) or not isinstance(
        raw_confidence, (int, float, str)
    ):
        return Field[float](value=None, source="meta.json:ocr_confidence")
    try:
        value = float(raw_confidence)
    except ValueError:
        return Field[float](
            value=None,
            evidence=str(raw_confidence),
            source="meta.json:ocr_confidence",
        )
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return Field[float](
            value=None,
            evidence=str(raw_confidence),
            source="meta.json:ocr_confidence",
        )
    return Field[float](
        value=value,
        evidence=str(raw_confidence),
        source="meta.json:ocr_confidence",
    )


def _is_low_confidence(
    source: Source, confidence: Field[float] | None
) -> bool:
    """Apply the configured OCR threshold, treating absent confidence cautiously."""
    if source != "photo":
        return False
    threshold = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.80"))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("OCR_CONFIDENCE_THRESHOLD must be between 0 and 1")
    return confidence is None or confidence.value is None or confidence.value < threshold


def ingest(meta_path: Path) -> Submission:
    """Read one payload and metadata file into a received submission record."""
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("submission metadata must be a JSON object")

    raw_source = meta.get("source")
    source_values: dict[str, Source] = {
        "portal": "portal",
        "email": "email",
        "whatsapp": "whatsapp",
        "photo": "photo",
    }
    source = source_values.get(raw_source) if isinstance(raw_source, str) else None
    if source is None:
        raise ValueError("metadata must include a supported source")
    original_filename = meta.get("original_filename")
    if not isinstance(original_filename, str) or not original_filename.strip():
        raise ValueError("metadata must include original_filename")

    payload_path = submission_path_for_meta(meta_path)
    payload_bytes = payload_path.read_bytes()
    text = payload_bytes.decode("utf-8")
    sha256 = hashlib.sha256(payload_bytes).hexdigest()
    header_value = meta.get("raw_sender_or_email_header")
    header = header_value if isinstance(header_value, str) else ""
    email_match = EMAIL_PATTERN.search(header)
    email = email_match.group(0) if email_match is not None else None
    raw_identifier = _raw_identifier(text, header, email)
    source_message_id_value = meta.get("source_message_id")
    source_message_id = (
        source_message_id_value
        if isinstance(source_message_id_value, str)
        and source_message_id_value.strip()
        else original_filename
    )
    submission_id = make_submission_id(source, source_message_id, [sha256])
    ocr_confidence = _ocr_confidence(source, meta)
    low_confidence = _is_low_confidence(source, ocr_confidence)
    raw_attachments = meta.get("attachments")
    attachments = (
        [
            item.strip()
            for item in raw_attachments
            if isinstance(item, str) and item.strip()
        ]
        if isinstance(raw_attachments, list)
        else []
    )
    source_field = Field[Source](
        value=source,
        evidence=f"source: {source}",
        source="meta.json",
    )
    email_field = (
        Field[str](
            value=email,
            evidence=email_match.group(0),
            source="sender_header",
        )
        if email is not None and email_match is not None
        else None
    )
    header_roll_match = find_roll_in_header(text)
    header_roll_field = (
        Field[str](
            value="/".join(header_roll_match[0]),
            evidence=header_roll_match[1],
            source="submission_header",
        )
        if header_roll_match is not None
        else None
    )
    question_numbers = _question_numbers(meta_path)
    unknown_questions = (
        {
            question_no: Field[bool](value=None, source="low_confidence_ocr")
            for question_no in question_numbers
        }
        if low_confidence
        else {}
    )
    return Submission(
        submission_id=submission_id,
        student_id=Field[str](value=None),
        received_at=_received_at(meta),
        files=[
            FileRef(
                path=str(payload_path.resolve()),
                original_filename=original_filename,
                source=source,
                sha256=sha256,
            )
        ],
        questions_answered=unknown_questions,
        version=None,
        is_latest=None,
        on_time=Field[bool](value=None),
        extension_until=None,
        state=State.RECEIVED,
        source=source_field,
        source_message_id=source_message_id,
        raw_identifier=raw_identifier,
        email=email_field,
        header_roll=header_roll_field,
        extracted_text=text,
        low_confidence=low_confidence,
        ocr_confidence=ocr_confidence,
        attachments=attachments,
    )
