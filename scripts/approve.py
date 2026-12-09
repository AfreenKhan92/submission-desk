"""List CS201 draft assessments and record professor approve/edit-mark/reject decisions."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk import audit_log, feedback, identity_store
from submission_desk.assess_cs201 import (
    assess_blind_token,
    compute_final_draft_marks,
    get_band_drafts,
    load_banded_rubric,
)
from submission_desk.agent_runtime import AskFn
from submission_desk.orchestrator import PipelineItem, run_pipeline
from submission_desk.states import State, transition

DEFAULT_DB_DIR = ROOT / "data" / "runtime" / "cs201" / "db"
TARGET_STUDENT_IDS = ("CSE/22/019", "CSE/22/003", "CSE/22/021", "CSE/22/014")


def _connect_summary(identity_db_path: Path) -> sqlite3.Connection:
    identity_db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(identity_db_path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cs201_draft_summaries (
            submission_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            token TEXT NOT NULL,
            raw_marks REAL,
            q1_penalty REAL NOT NULL DEFAULT 0,
            late_penalty_pct INTEGER,
            final_marks REAL,
            edited_marks REAL,
            decision TEXT NOT NULL DEFAULT 'pending',
            reviewed_by TEXT,
            reviewed_at TEXT
        )
        """
    )
    return connection


def save_draft_summary(
    *,
    submission_id: str,
    student_id: str,
    token: str,
    raw_marks: float | None,
    q1_penalty: float,
    late_penalty_pct: int | None,
    final_marks: float | None,
    identity_db_path: Path,
) -> None:
    """Store deterministic penalty-adjusted totals alongside identity workflow state."""
    with closing(_connect_summary(identity_db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO cs201_draft_summaries (
                submission_id, student_id, token, raw_marks,
                q1_penalty, late_penalty_pct, final_marks
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(submission_id) DO UPDATE SET
                token = excluded.token,
                raw_marks = excluded.raw_marks,
                q1_penalty = excluded.q1_penalty,
                late_penalty_pct = excluded.late_penalty_pct,
                final_marks = excluded.final_marks
            """,
            (
                submission_id,
                student_id,
                token,
                raw_marks,
                q1_penalty,
                late_penalty_pct,
                final_marks,
            ),
        )


def list_drafts(db_dir: Path) -> list[dict]:
    """Return joined identity summary + blind question drafts for review."""
    id_db = db_dir / "identity.sqlite3"
    ass_db = db_dir / "assessment.sqlite3"
    if not id_db.is_file():
        return []
    with closing(_connect_summary(id_db)) as conn:
        rows = conn.execute(
            """
            SELECT submission_id, student_id, token, raw_marks,
                   q1_penalty, late_penalty_pct, final_marks,
                   edited_marks, decision
            FROM cs201_draft_summaries
            ORDER BY student_id
            """
        ).fetchall()
    out: list[dict] = []
    for row in rows:
        sub = identity_store.get_workflow_submission(row[0], id_db)
        student = identity_store.get_student(row[1], id_db)
        drafts = get_band_drafts(row[2], ass_db)
        out.append(
            {
                "submission_id": row[0],
                "student_id": row[1],
                "student_name": student.name if student else row[1],
                "token": row[2],
                "raw_marks": row[3],
                "q1_penalty": row[4],
                "late_penalty_pct": row[5],
                "final_marks": row[6],
                "edited_marks": row[7],
                "decision": row[8],
                "state": sub.state.value if sub else "unknown",
                "questions": drafts,
                "feedback_lines": feedback.get_feedback_draft(row[2], ass_db),
            }
        )
    return out


def apply_decision(
    submission_id: str,
    action: str,
    reviewer: str,
    *,
    edited_marks: float | None = None,
    reason: str = "",
    db_dir: Path = DEFAULT_DB_DIR,
) -> State:
    """Apply approve / edit-mark / reject and log the transition in audit_log."""
    id_db = db_dir / "identity.sqlite3"
    audit_db = db_dir / "audit.sqlite3"
    submission = identity_store.get_workflow_submission(submission_id, id_db)
    if submission is None:
        raise ValueError(f"submission not found: {submission_id}")

    if action == "approve":
        target = State.APPROVED
        note = reason or "Professor approved draft marks."
    elif action == "edit-mark":
        if edited_marks is None:
            raise ValueError("edited_marks is required for edit-mark")
        target = State.APPROVED
        note = reason or f"Professor edited mark to {edited_marks} and approved."
    elif action == "reject":
        target = State.READY_TO_ASSESS
        note = reason or "Professor rejected draft for re-assessment."
    else:
        raise ValueError(f"unsupported action: {action}")

    transition(
        submission,
        target,
        actor="human",
        reason=note,
        audit_db_path=audit_db,
    )
    identity_store.save_workflow_snapshot(submission, id_db)
    with closing(_connect_summary(id_db)) as conn, conn:
        conn.execute(
            """
            UPDATE cs201_draft_summaries
            SET edited_marks = COALESCE(?, edited_marks),
                decision = ?,
                reviewed_by = ?,
                reviewed_at = ?
            WHERE submission_id = ?
            """,
            (
                edited_marks,
                action,
                reviewer,
                datetime.now(timezone.utc).isoformat(),
                submission_id,
            ),
        )
    audit_log.log_transition(
        submission_id=submission_id,
        actor=reviewer,
        from_state="draft_review",
        to_state=target.value,
        reason=note,
        db_path=audit_db,
    )
    return submission.state


def run_cs201_draft_assessment(
    runtime_dir: Path,
    db_dir: Path,
    *,
    pipeline_results: list[PipelineItem] | None = None,
    target_student_ids: tuple[str, ...] = TARGET_STUDENT_IDS,
    rubric_csv_path: Path = ROOT / "data" / "cs201" / "course" / "rubric.csv",
    ask_fn: AskFn | None = None,
) -> list[dict]:
    """Run blind banded assessment for the 4 target CS201 students and save draft_ready."""
    db_dir.mkdir(parents=True, exist_ok=True)
    id_db = db_dir / "identity.sqlite3"
    sub_db = db_dir / "submissions.sqlite3"
    ass_db = db_dir / "assessment.sqlite3"
    rev_db = db_dir / "review.sqlite3"
    aud_db = db_dir / "audit.sqlite3"
    cache_db = db_dir / "llm_cache.sqlite3"

    if pipeline_results is None:
        pipeline_results = run_pipeline(
            runtime_dir,
            assess_limit=0,
            identity_db_path=id_db,
            submission_db_path=sub_db,
            assessment_db_path=ass_db,
            review_db_path=rev_db,
            audit_db_path=aud_db,
            trace_path=db_dir / "trace.log",
        )

    rubric = load_banded_rubric(rubric_csv_path)
    target_set = set(target_student_ids)
    assessed_drafts = []
    for item in pipeline_results:
        sub = item.submission
        sid = sub.student_id.value
        if (
            sid not in target_set
            or sub.is_latest is not True
            or sub.state != State.READY_TO_ASSESS
        ):
            continue
        token = identity_store.blind_export_token(sub.submission_id, id_db)
        if token is None:
            continue
        drafts = assess_blind_token(
            token,
            rubric,
            ask_fn=ask_fn,
            cache_db_path=cache_db,
            review_db_path=rev_db,
            audit_db_path=aud_db,
            assessment_db_path=ass_db,
        )
        assessed_drafts.extend(drafts)
        late_pct = item.lateness.penalty_pct if item.lateness is not None else 0
        q1_over = "q1_over_200_words" in item.flags
        raw_marks, q1_pen, final_marks = compute_final_draft_marks(
            drafts,
            late_penalty_pct=late_pct,
            q1_over_200_words=q1_over,
        )
        persisted = identity_store.get_workflow_submission(sub.submission_id, id_db)
        if persisted is not None and persisted.state == State.READY_TO_ASSESS:
            transition(
                persisted,
                State.DRAFT_READY,
                actor="system",
                reason="CS201 blind banded draft assessment completed.",
                audit_db_path=aud_db,
            )
            identity_store.save_workflow_snapshot(persisted, id_db)
        save_draft_summary(
            submission_id=sub.submission_id,
            student_id=sid,
            token=token,
            raw_marks=raw_marks,
            q1_penalty=q1_pen or 0.0,
            late_penalty_pct=late_pct,
            final_marks=final_marks,
            identity_db_path=id_db,
        )
        if persisted is not None and persisted.state == State.DRAFT_READY:
            feedback.save_feedback_draft(
                token,
                feedback.build_feedback_lines(
                    drafts,
                    q1_over_200_words=q1_over,
                ),
                ass_db,
            )
    q1_over_limit_count = sum(
        "q1_over_200_words" in item.flags for item in pipeline_results
    )
    feedback.save_class_summary(
        feedback.build_class_summary(
            assessed_drafts,
            q1_over_limit_count=q1_over_limit_count,
        ),
        ass_db,
    )
    return list_drafts(db_dir)


def main() -> int:
    """Interactive professor review CLI for CS201 draft assessments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--reviewer", default="prof.mitra")
    parser.add_argument(
        "--run-drafts",
        action="store_true",
        help="Generate blind drafts for Sneha, Aarav, Priya, Meghna v2 and print them",
    )
    args = parser.parse_args()

    if args.run_drafts:
        drafts = run_cs201_draft_assessment(
            ROOT / "data" / "runtime" / "cs201", args.db_dir
        )
        for item in drafts:
            print(
                f"{item['student_id']} ({item['student_name']}) | state={item['state']} | "
                f"raw={item['raw_marks']} q1_pen={item['q1_penalty']} "
                f"late_pct={item['late_penalty_pct']} final={item['final_marks']}"
            )
            for q in item["questions"]:
                print(
                    f"  Q{q.question_no}: band={q.band} marks={q.suggested_marks} "
                    f"status={q.status} quote_ok={q.quote_ok} conf={q.confidence:.2f} "
                    f"reason={q.reason}"
                )
            for line in item["feedback_lines"]:
                print(f"  Feedback preview: {line}")
        for line in feedback.get_class_summary(args.db_dir / "assessment.sqlite3"):
            print(f"Class summary: {line}")
        return 0

    drafts = list_drafts(args.db_dir)
    if not drafts:
        print(f"No drafts found in {args.db_dir}. Run scripts/run_all.py first.")
        return 0

    for item in drafts:
        print(
            f"\n{item['student_id']} ({item['student_name']}) | "
            f"state={item['state']} | token={item['token'][:8]} | "
            f"raw={item['raw_marks']} q1_pen={item['q1_penalty']} "
            f"late_pct={item['late_penalty_pct']} final={item['final_marks']} "
            f"decision={item['decision']}"
        )
        for q in item["questions"]:
            print(
                f"  Q{q.question_no}: band={q.band} marks={q.suggested_marks} "
                f"status={q.status} quote_ok={q.quote_ok} conf={q.confidence:.2f} "
                f"reason={q.reason}"
            )
        for line in item["feedback_lines"]:
            print(f"  Feedback preview: {line}")
        if item["state"] != State.DRAFT_READY.value:
            continue
        choice = input("Action [approve / edit-mark / reject / skip]: ").strip().lower()
        if choice == "approve":
            new_state = apply_decision(item["submission_id"], "approve", args.reviewer, db_dir=args.db_dir)
            print(f"  -> moved to {new_state.value}")
        elif choice == "edit-mark":
            val = float(input("Enter final mark: ").strip())
            new_state = apply_decision(
                item["submission_id"],
                "edit-mark",
                args.reviewer,
                edited_marks=val,
                db_dir=args.db_dir,
            )
            print(f"  -> edited mark={val}, moved to {new_state.value}")
        elif choice == "reject":
            new_state = apply_decision(item["submission_id"], "reject", args.reviewer, db_dir=args.db_dir)
            print(f"  -> moved to {new_state.value}")

    for line in feedback.get_class_summary(args.db_dir / "assessment.sqlite3"):
        print(f"Class summary: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
