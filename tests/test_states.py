"""Tests for the guarded, audited submission state machine."""

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from submission_desk import audit_log
from submission_desk.schemas import Field, Submission
from submission_desk.states import State, TRANSITIONS, transition


def make_submission(state: State, stuck_from: State | None = None) -> Submission:
    """Build the smallest complete submission for workflow tests."""
    return Submission(
        submission_id="submission-1",
        student_id=Field[str](value="student-1", evidence="portal record"),
        received_at=Field[datetime](value=None),
        files=[],
        questions_answered={},
        version=1,
        is_latest=True,
        on_time=Field[bool](value=None),
        extension_until=None,
        state=state,
        stuck_from=stuck_from,
    )


def test_every_allowed_transition_updates_and_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each allowed state edge writes exactly one reviewable audit row."""
    audit_path = tmp_path / "audit.sqlite3"
    monkeypatch.setattr(audit_log, "DEFAULT_AUDIT_DB_PATH", audit_path)

    expected_pairs: set[tuple[str, str]] = set()
    for from_state, destinations in TRANSITIONS.items():
        if from_state == State.STUCK:
            continue
        for to_state in destinations:
            submission = make_submission(from_state)
            actor = "system" if to_state == State.STUCK else "professor"
            transition(submission, to_state, actor=actor, reason="reviewed")
            assert submission.state == to_state
            assert submission.stuck_from == (
                from_state if to_state == State.STUCK else None
            )
            expected_pairs.add((from_state.value, to_state.value))

    for origin in State:
        if origin in {State.STUCK, State.FEEDBACK_SENT}:
            continue
        submission = make_submission(State.STUCK, stuck_from=origin)
        transition(submission, origin, actor="human", reason="recovered")
        assert submission.state == origin
        assert submission.stuck_from is None
        expected_pairs.add((State.STUCK.value, origin.value))

    with sqlite3.connect(audit_path) as connection:
        rows = connection.execute(
            """
            SELECT submission_id, actor, timestamp, from_state, to_state, reason
            FROM audit_log
            """
        ).fetchall()
    assert {(row[3], row[4]) for row in rows} == expected_pairs
    assert len(rows) == len(expected_pairs)
    assert all(
        row[0] == "submission-1"
        and row[1] in {"professor", "system", "human"}
        and row[2]
        and row[5] in {"reviewed", "recovered"}
        for row in rows
    )


def test_every_disallowed_state_pair_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No unlisted lifecycle edge, including a self-transition, is accepted."""
    monkeypatch.setattr(
        audit_log, "DEFAULT_AUDIT_DB_PATH", tmp_path / "audit.sqlite3"
    )

    for from_state in State:
        origin = State.RECEIVED if from_state == State.STUCK else None
        allowed = (
            {origin}
            if from_state == State.STUCK
            else TRANSITIONS[from_state]
        )
        for to_state in State:
            if to_state not in allowed:
                submission = make_submission(from_state, stuck_from=origin)
                actor = "human" if from_state == State.STUCK else "professor"
                with pytest.raises(ValueError):
                    transition(submission, to_state, actor=actor, reason="test")
                assert submission.state == from_state
            elif to_state == State.STUCK:
                submission = make_submission(from_state)
                with pytest.raises(ValueError):
                    transition(submission, to_state, actor="professor", reason="test")
                assert submission.state == from_state

    if (tmp_path / "audit.sqlite3").exists():
        with sqlite3.connect(tmp_path / "audit.sqlite3") as connection:
            count = connection.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        assert count == 0


def test_stuck_transition_requires_system_reason_and_exact_human_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed step is recoverable only to its saved origin by a human."""
    monkeypatch.setattr(
        audit_log, "DEFAULT_AUDIT_DB_PATH", tmp_path / "audit.sqlite3"
    )
    submission = make_submission(State.READY_TO_ASSESS)

    with pytest.raises(ValueError):
        transition(submission, State.STUCK, actor="system", reason=" ")
    assert submission.state == State.READY_TO_ASSESS

    transition(submission, State.STUCK, actor="system", reason="matcher failed")
    assert submission.stuck_from == State.READY_TO_ASSESS
    with pytest.raises(ValueError):
        transition(
            submission, State.DRAFT_READY, actor="human", reason="wrong recovery"
        )
    with pytest.raises(ValueError):
        transition(
            submission,
            State.READY_TO_ASSESS,
            actor="system",
            reason="not a human",
        )
    transition(
        submission, State.READY_TO_ASSESS, actor="human", reason="recovered"
    )
    assert submission.stuck_from is None


def test_stuck_submission_requires_a_recoverable_origin() -> None:
    """A terminal or stuck state can never be recorded as the recovery origin."""
    for invalid_origin in (State.STUCK, State.FEEDBACK_SENT):
        with pytest.raises(ValueError, match="non-terminal"):
            make_submission(State.STUCK, stuck_from=invalid_origin)


def test_audit_log_rejects_mutation(tmp_path: Path) -> None:
    """The audit trail cannot be edited or removed through its database."""
    path = tmp_path / "audit.sqlite3"
    audit_log.log_transition("s1", "professor", "received", "ready_to_assess", "ok", path)

    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE audit_log SET reason = 'changed'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM audit_log")
