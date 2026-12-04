"""Submission queue states and their explicitly permitted transitions."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from submission_desk import audit_log

if TYPE_CHECKING:
    from submission_desk.schemas import Submission


class State(StrEnum):
    """Lifecycle states for a submission."""

    RECEIVED = "received"
    NEEDS_MATCHING = "needs_matching"
    READY_TO_ASSESS = "ready_to_assess"
    DRAFT_READY = "draft_ready"
    APPROVED = "approved"
    FEEDBACK_SENT = "feedback_sent"
    STUCK = "stuck"


TRANSITIONS: dict[State, frozenset[State]] = {
    State.RECEIVED: frozenset(
        {State.NEEDS_MATCHING, State.READY_TO_ASSESS, State.STUCK}
    ),
    State.NEEDS_MATCHING: frozenset({State.READY_TO_ASSESS, State.STUCK}),
    State.READY_TO_ASSESS: frozenset({State.DRAFT_READY, State.STUCK}),
    State.DRAFT_READY: frozenset(
        {State.APPROVED, State.READY_TO_ASSESS, State.STUCK}
    ),
    State.APPROVED: frozenset({State.FEEDBACK_SENT, State.STUCK}),
    State.FEEDBACK_SENT: frozenset(),
    State.STUCK: frozenset(),
}


def transition(
    submission: Submission,
    new_state: State,
    actor: str,
    reason: str,
    audit_db_path: Path | None = None,
) -> None:
    """Audit valid workflow moves and restrict stuck recovery to a human."""
    current_state = submission.state
    if current_state == State.STUCK:
        valid = (
            new_state == submission.stuck_from
            and actor == "human"
            and submission.stuck_from is not None
        )
    elif new_state == State.STUCK:
        valid = (
            current_state != State.FEEDBACK_SENT
            and actor == "system"
            and bool(reason.strip())
        )
    else:
        valid = new_state in TRANSITIONS[current_state]

    if not valid:
        raise ValueError(
            f"transition from {current_state.value} to {new_state.value} is not allowed"
        )
    audit_log.log_transition(
        submission_id=submission.submission_id,
        actor=actor,
        from_state=current_state.value,
        to_state=new_state.value,
        reason=reason,
        db_path=audit_db_path,
    )
    if new_state == State.STUCK:
        submission.stuck_from = current_state
    elif current_state == State.STUCK:
        submission.stuck_from = None
    submission.state = new_state
