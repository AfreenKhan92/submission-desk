"""Test that extension confirmation gates rules.compute_lateness."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import BaseModel

from submission_desk import rules
from submission_desk.triage_agent import (
    TriageResult,
    confirm_extension,
    get_confirmed_extension,
    triage_message,
)

IST = timezone(timedelta(hours=5, minutes=30))


def test_priya_is_late_before_confirm_and_on_time_after_confirm(tmp_path: Path) -> None:
    """An extension grant in M2 stays inactive until human confirm_extension."""
    deadline = datetime(2026, 11, 27, 23, 59, 0, tzinfo=IST)
    priya_received = datetime(2026, 11, 29, 16, 5, 50, tzinfo=IST)
    message = {
        "message_id": "M2",
        "channel": "email",
        "sender": "Ritam Bose <ritam.bose@example.edu>",
        "sender_email": "ritam.bose@example.edu",
        "subject": "Re: CS201 A3 - laptop crashed, need extension please",
        "body": (
            "Sir, FYI: I have granted Priya Mondal (CSE/22/021) an extension "
            "for Assignment 3 until Monday 30 Nov, 23:59 IST because of the laptop failure."
        ),
    }

    def fake_ask(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
        return TriageResult(
            message_id="M2",
            category="extension_grant",
            student_name_as_written="Priya Mondal",
            until_text="Monday 30 Nov, 23:59 IST",
            evidence_quote=(
                "I have granted Priya Mondal (CSE/22/021) an extension "
                "for Assignment 3 until Monday 30 Nov, 23:59 IST"
            ),
            confidence=0.95,
        )

    db_kwargs = {
        "cache_db_path": tmp_path / "cache.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "identity_db_path": tmp_path / "identity.sqlite3",
    }

    triaged = triage_message(message, ask_fn=fake_ask, **db_kwargs)
    assert triaged.confirmation_item_id == "M2:extension_confirm"

    before_ext = get_confirmed_extension("CSE/22/021", db_kwargs["identity_db_path"])
    assert before_ext is None
    before_lateness = rules.compute_lateness(priya_received, deadline, None)
    assert before_lateness.band == "late_25"
    assert before_lateness.penalty_pct == 25

    confirm_extension(
        "M2:extension_confirm",
        "prof-mitra",
        identity_db_path=db_kwargs["identity_db_path"],
        review_db_path=db_kwargs["review_db_path"],
        audit_db_path=db_kwargs["audit_db_path"],
    )

    after_ext = get_confirmed_extension("CSE/22/021", db_kwargs["identity_db_path"])
    assert after_ext is not None and after_ext.value is not None
    after_lateness = rules.compute_lateness(priya_received, deadline, after_ext.value)
    assert after_lateness.band == "on_time"
    assert after_lateness.penalty_pct == 0
