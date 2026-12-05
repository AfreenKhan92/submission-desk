"""Triage agent for classifying M1-M5 messages and gating extension grants."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field as PydanticField

from submission_desk import audit_log, identity_store, review_queue
from submission_desk.agent_runtime import AskFn, StepResult, run_llm_step
from submission_desk.schemas import Field

IST = timezone(timedelta(hours=5, minutes=30))
AUTHORISED_SENDERS = frozenset(
    {"ritam.bose@example.edu", "s.mitra@example.edu"}
)
AUTHORISED_PREFIXES = ("ritam.bose@", "s.mitra@")

TriageCategory = Literal[
    "extension_request",
    "extension_grant",
    "submission",
    "question",
    "chatter",
]


class TriageResult(BaseModel):
    """Structured triage output extracted from one message."""

    message_id: str
    category: TriageCategory
    student_name_as_written: str | None = None
    until_text: str | None = None
    evidence_quote: str
    confidence: float = PydanticField(ge=0.0, le=1.0)


@dataclass(frozen=True)
class TriagedMessage:
    """Combined LLM extraction and deterministic policy outcome."""

    message_id: str
    step: StepResult
    effective_category: TriageCategory | None
    parsed_until: datetime | None
    quote_ok: bool
    confirmation_item_id: str | None = None


def is_authorised_sender(sender_email: str | None) -> bool:
    """Check authorised TA/professor senders in code, never by the model."""
    if not sender_email:
        return False
    normalized = sender_email.strip().casefold()
    return normalized in AUTHORISED_SENDERS or normalized.startswith(
        AUTHORISED_PREFIXES
    )


def parse_until_text(
    until_text: str | None, *, default_year: int = 2026
) -> datetime | None:
    """Parse explicit date/time phrases into an aware +05:30 datetime."""
    if not until_text or not until_text.strip():
        return None
    cleaned = until_text.strip()
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=IST)
    except ValueError:
        pass

    match = re.search(
        r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)?\s*"
        r"(\d{1,2})\s+([A-Za-z]+)(?:\s+(\d{4}))?(?:,|\s)+(\d{1,2}):(\d{2})",
        cleaned,
        re.IGNORECASE,
    )
    if match is None:
        return None
    day = int(match.group(1))
    month_name = match.group(2)[:3].title()
    year = int(match.group(3)) if match.group(3) else default_year
    hour = int(match.group(4))
    minute = int(match.group(5))
    try:
        parsed = datetime.strptime(
            f"{day} {month_name} {year} {hour:02d}:{minute:02d}",
            "%d %b %Y %H:%M",
        )
    except ValueError:
        return None
    return parsed.replace(tzinfo=IST)


def _connect_pending(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or identity_store.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS pending_extensions (
            item_id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL,
            student_id TEXT,
            student_name TEXT,
            extension_until TEXT NOT NULL,
            evidence TEXT NOT NULL,
            source TEXT NOT NULL,
            confirmed_by TEXT,
            confirmed_at TEXT
        )
        """
    )
    return connection


def save_pending_extension(
    item_id: str,
    message_id: str,
    student_id: str | None,
    student_name: str | None,
    extension_until: datetime,
    evidence: str,
    db_path: Path | None = None,
) -> None:
    """Stage a proposed extension without activating it in extension_grants."""
    with closing(_connect_pending(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO pending_extensions (
                item_id, message_id, student_id, student_name,
                extension_until, evidence, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO NOTHING
            """,
            (
                item_id,
                message_id,
                student_id,
                student_name,
                extension_until.isoformat(),
                evidence,
                f"triage:{message_id}",
            ),
        )


def confirm_extension(
    item_id: str,
    reviewer: str,
    *,
    student_id: str | None = None,
    identity_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
) -> Field[datetime]:
    """Human confirmation activates a proposed extension and logs the audit trail."""
    with closing(_connect_pending(identity_db_path)) as connection:
        row = connection.execute(
            """
            SELECT message_id, student_id, student_name, extension_until,
                   evidence, source, confirmed_at
            FROM pending_extensions
            WHERE item_id = ?
            """,
            (item_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"pending extension not found: {item_id}")
    if row[6] is not None:
        raise ValueError(f"extension already confirmed: {item_id}")

    resolved_student_id = student_id or row[1]
    if not resolved_student_id:
        raise ValueError(f"student_id is required to confirm extension: {item_id}")

    until_dt = datetime.fromisoformat(row[3])
    evidence = (
        f"Confirmed by {reviewer} ({row[5]}): {row[4]} "
        f"[extension_until {until_dt.isoformat()}]"
    )
    review_queue.resolve_item(item_id, reviewer, review_db_path)
    audit_log.log_transition(
        submission_id=item_id,
        actor=reviewer,
        from_state="pending_extension",
        to_state="confirmed_extension",
        reason=evidence,
        db_path=audit_db_path,
    )
    with closing(_connect_pending(identity_db_path)) as connection, connection:
        connection.execute(
            """
            UPDATE pending_extensions
            SET student_id = ?, confirmed_by = ?, confirmed_at = ?
            WHERE item_id = ?
            """,
            (
                resolved_student_id,
                reviewer,
                datetime.now(timezone.utc).isoformat(),
                item_id,
            ),
        )
    field = Field[datetime](
        value=until_dt,
        evidence=evidence,
        source=row[5],
    )
    existing_grants = {}
    existing = identity_store.get_extension_grant(
        resolved_student_id, identity_db_path
    )
    if existing is not None:
        existing_grants[resolved_student_id] = field
    else:
        existing_grants[resolved_student_id] = field
    with closing(identity_store._connect(identity_db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO extension_grants
                (student_id, extension_until, evidence, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                extension_until = excluded.extension_until,
                evidence = excluded.evidence,
                source = excluded.source
            """,
            (
                resolved_student_id,
                until_dt.isoformat(),
                evidence,
                row[5],
            ),
        )
    return field


def get_confirmed_extension(
    student_id: str, identity_db_path: Path | None = None
) -> Field[datetime] | None:
    """Return an active confirmed extension for a student, or None if unconfirmed."""
    return identity_store.get_extension_grant(student_id, identity_db_path)


def _resolve_student_id_hint(
    body: str, student_name: str | None
) -> str | None:
    """Extract explicit roll if written in body; otherwise None for human confirmation."""
    match = re.search(r"CSE/\d{2}/\d{3}", body, re.IGNORECASE)
    return match.group(0).upper() if match is not None else None


def triage_message(
    message: dict[str, Any],
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
    identity_db_path: Path | None = None,
) -> TriagedMessage:
    """Classify one message via run_llm_step and apply deterministic extension rules."""
    message_id = str(message["message_id"])
    body = str(message.get("body", ""))
    sender = str(message.get("sender", ""))
    sender_email = message.get("sender_email")
    subject = str(message.get("subject", ""))
    channel = str(message.get("channel", "email"))

    prompt = (
        "Classify this course message and copy an exact verbatim quote from the body.\n"
        f"message_id: {message_id}\n"
        f"channel: {channel}\n"
        f"from: {sender}\n"
        f"subject: {subject}\n"
        f"body:\n{body}\n\n"
        "Categories:\n"
        "- extension_request: student asks for an extension or asks to excuse late work\n"
        "- extension_grant: TA or professor explicitly states they granted an extension\n"
        "- submission: sender attaches/submits their assignment by email\n"
        "- question: a question about rules or concepts\n"
        "- chatter: group chat discussion or mixed chatter\n"
        "Rules:\n"
        "- evidence_quote MUST be copied verbatim (exact substring) from the body above.\n"
        "- Put the exact date/time phrase in until_text only if a specific deadline is stated, else null.\n"
        "- student_name_as_written: the student's name as written in the message, or null."
    )

    def quote_in_body(value: BaseModel) -> str | None:
        assert isinstance(value, TriageResult)
        if not value.evidence_quote.strip() or value.evidence_quote not in body:
            return "evidence_quote is not an exact verbatim substring of body"
        return None

    step = run_llm_step(
        "triage",
        prompt,
        TriageResult,
        validators=[quote_in_body],
        min_confidence=min_confidence,
        subject_id=message_id,
        system=(
            "Return valid JSON only. Copy evidence_quote verbatim from the body."
        ),
        ask_fn=ask_fn,
        cache_db_path=cache_db_path,
        review_db_path=review_db_path,
        audit_db_path=audit_db_path,
    )

    if not isinstance(step.value, TriageResult):
        return TriagedMessage(
            message_id=message_id,
            step=step,
            effective_category=None,
            parsed_until=None,
            quote_ok=False,
        )

    triage_val = step.value
    quote_ok = bool(triage_val.evidence_quote.strip()) and (
        triage_val.evidence_quote in body
    )
    effective_category = triage_val.category
    if effective_category == "extension_grant" and not is_authorised_sender(
        sender_email
    ):
        effective_category = "extension_request"

    parsed_until: datetime | None = None
    confirmation_item_id: str | None = None
    if effective_category == "extension_grant" and step.status != "needs_human":
        parsed_until = parse_until_text(triage_val.until_text)
        if parsed_until is not None:
            confirmation_item_id = f"{message_id}:extension_confirm"
            student_hint = _resolve_student_id_hint(
                body, triage_val.student_name_as_written
            )
            reason = (
                f"Proposed extension from {sender_email or sender} for "
                f"{triage_val.student_name_as_written or 'unknown'} "
                f"({student_hint or 'roll unconfirmed'}) until "
                f"{parsed_until.isoformat()} | quote={triage_val.evidence_quote!r}"
            )
            save_pending_extension(
                confirmation_item_id,
                message_id,
                student_hint,
                triage_val.student_name_as_written,
                parsed_until,
                triage_val.evidence_quote,
                db_path=identity_db_path,
            )
            review_queue.add_item(
                confirmation_item_id,
                "extension_confirm",
                reason,
                review_db_path,
            )

    return TriagedMessage(
        message_id=message_id,
        step=step,
        effective_category=effective_category,
        parsed_until=parsed_until,
        quote_ok=quote_ok,
        confirmation_item_id=confirmation_item_id,
    )


def triage_messages(
    messages_path: Path,
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
    identity_db_path: Path | None = None,
) -> list[TriagedMessage]:
    """Run triage across all messages in runtime messages.json."""
    document = json.loads(Path(messages_path).read_text(encoding="utf-8"))
    return [
        triage_message(
            msg,
            min_confidence=min_confidence,
            ask_fn=ask_fn,
            cache_db_path=cache_db_path,
            review_db_path=review_db_path,
            audit_db_path=audit_db_path,
            identity_db_path=identity_db_path,
        )
        for msg in document["messages"]
    ]
