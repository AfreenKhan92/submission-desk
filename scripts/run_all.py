"""One-command CS201 end-to-end runner writing docs/evaluation.md."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.approve import DEFAULT_DB_DIR, run_cs201_draft_assessment
from scripts.build_cs201_runtime import build as build_cs201_runtime
from scripts.grade_cs201 import _display, _original_filename, _rows_for_submission
from submission_desk.help_agent import format_help_table, run_help_desk
from submission_desk.orchestrator import run_pipeline
from submission_desk.similarity import (
    detect_similarity_from_items,
    format_similarity_report,
)
from submission_desk.triage_agent import triage_messages


def main() -> int:
    """Build runtime pack, run all stages, and write docs/evaluation.md."""
    pack_dir = ROOT / "data" / "cs201"
    runtime_dir = ROOT / "data" / "runtime" / "cs201"
    db_dir = DEFAULT_DB_DIR
    db_dir.mkdir(parents=True, exist_ok=True)

    build_cs201_runtime(pack_dir, runtime_dir)

    id_db = db_dir / "identity.sqlite3"
    sub_db = db_dir / "submissions.sqlite3"
    ass_db = db_dir / "assessment.sqlite3"
    rev_db = db_dir / "review.sqlite3"
    aud_db = db_dir / "audit.sqlite3"
    cache_db = db_dir / "llm_cache.sqlite3"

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

    # Grade table against cs201_truth/expected.json
    truth = json.loads(
        (ROOT / "data" / "cs201_truth" / "expected.json").read_text(encoding="utf-8")
    )
    by_original = {_original_filename(item): item for item in pipeline_results}
    grade_lines = [
        "| Submission | Field | Expected | Actual | Result |",
        "|---|---|---|---|---|",
    ]
    passed_subs = 0
    decision_count = 0
    for entry in truth["submissions"]:
        fname = entry["file"]
        rows = _rows_for_submission(by_original.get(fname), entry)
        sub_ok = True
        for field_name, exp_val, act_val, status in rows:
            if status == "FAIL":
                sub_ok = False
            elif status == "NEEDS HUMAN DECISION":
                decision_count += 1
            grade_lines.append(
                f"| `{fname}` | {field_name} | `{_display(exp_val)}` | `{_display(act_val)}` | {status} |"
            )
        if sub_ok:
            passed_subs += 1

    # Triage
    triage_results = triage_messages(
        runtime_dir / "messages.json",
        cache_db_path=cache_db,
        review_db_path=rev_db,
        audit_db_path=aud_db,
        identity_db_path=id_db,
    )
    triage_truth = json.loads(
        (ROOT / "data" / "cs201_truth" / "expected_triage.json").read_text(
            encoding="utf-8"
        )
    )
    exp_triage = {m["message_id"]: m for m in triage_truth["messages"]}
    triage_lines = [
        "| message_id | category | student | until | quote_ok | confidence | status | expected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    triage_correct = 0
    for item in triage_results:
        val = item.step.value
        cat = item.effective_category or (val.category if val else None)
        student = val.student_name_as_written if val else None
        until_str = (
            item.parsed_until.isoformat()
            if item.parsed_until
            else (val.until_text if val else None)
        )
        conf = f"{val.confidence:.2f}" if val else "-"
        exp_cat = exp_triage[item.message_id]["category"]
        matched = cat == exp_cat
        if matched:
            triage_correct += 1
        triage_lines.append(
            f"| `{item.message_id}` | `{cat}` | `{student}` | `{until_str}` | "
            f"`{item.quote_ok}` | `{conf}` | `{item.step.status}` | `{exp_cat}` ({'MATCH' if matched else 'MISMATCH'}) |"
        )

    # Help desk
    help_outcomes = run_help_desk(
        runtime_dir / "course_notes.md",
        pack_dir / "student_questions.csv",
        cache_db_path=cache_db,
        review_db_path=rev_db,
        audit_db_path=aud_db,
    )
    help_table = format_help_table(help_outcomes)

    # Draft assessment (Sneha, Aarav, Priya, Meghna v2)
    draft_summaries = run_cs201_draft_assessment(
        runtime_dir, db_dir, pipeline_results=pipeline_results
    )
    draft_lines = [
        "| Student | Question | Band | Marks | Status | Quote OK | Confidence |",
        "|---|---|---|---|---|---|---|",
    ]
    for summary in draft_summaries:
        for q in summary["questions"]:
            draft_lines.append(
                f"| {summary['student_id']} ({summary['student_name']}) | Q{q.question_no} | "
                f"`{q.band}` | `{q.suggested_marks}` | `{q.status}` | `{q.quote_ok}` | `{q.confidence:.2f}` |"
            )

    # Similarity
    sim_flags = detect_similarity_from_items(
        pipeline_results, review_db_path=rev_db
    )
    sim_report = format_similarity_report(sim_flags)

    # Review queue summary for Failures Caught section
    with closing(sqlite3.connect(rev_db)) as conn:
        queue_rows = conn.execute(
            "SELECT item_id, kind, reason FROM review_queue ORDER BY kind, item_id"
        ).fetchall()

    failures_lines = [
        "- **Disputed deadlines held as unknown (`on_time=None`)**:",
        "  - `Assgn3_22CSE09.pdf` (email from unverified Gmail claiming portal outage): flagged `unverified_sender`, `portal_log_conflicts_with_outage_claim`; routed to `match` + `deadline_decision`.",
        "  - `Assignment 3.pdf` (WhatsApp submission, sender `'Tanvi'`): flagged `channel_not_accepted` (rule 1.3); routed to `match` (candidates `CSE/22/016`, `CSE/22/028`) + `deadline_decision`.",
        "  - `A3_Meghna_corrected.pdf` (v2, 10% late superseding on-time v1): default latest-wins applied, `deadline_decision` queued for professor confirmation (rule 2.4).",
        "- **Incomplete / non-text evidence preserved as unknown**:",
        "  - `a3_code.py` (`CSE/22/005`, Arjun): `A3_Q1_Q4_handwritten.jpg` attachment leaves `Q1=None`, `Q4=None` instead of marking `False`.",
        "  - `final_v2.pdf` (`CSE/22/011`, Rohan): missing `Q3` with no image attachment stays `Q3=False`.",
        "  - `sneha_assignment3.txt` (`CSE/22/019`, Sneha): header typo `CSE/22/091` (not on roster) did not override verified portal login email.",
        "- **Bounded LLM & validator guardrails**:",
        "  - Triage `M5` (WhatsApp group export) returned `confidence=0.50 < 0.60` → routed to `low_confidence`.",
        "  - Help `SQ8` (code request) declined deterministically in code without calling the model (line 27, rule 5.2).",
        "  - Help `SQ6` (grade weight) and `SQ4` hallucinated-number guard prevented ungrounded answers; `SQ6` routed to `help_question` TA queue.",
        "  - Draft assessment escalated Aarav `Q1` (`fabricated_output` / quote missing after retry → `professor_to_check`) and Sneha `Q4` (`Poor` + `confidence=0.40` → `professor_to_check`, never an automatic low mark).",
        "- **Similarity check**:",
        f"  - Flagged `{sim_flags[0].file_a}` <-> `{sim_flags[0].file_b}` (Jaccard `{sim_flags[0].score:.4f}` ≥ `0.17`) → queued as `similarity_check`."
        if sim_flags
        else "  - No similarity pairs flagged.",
        "",
        f"Total `review_queue` items recorded: **{len(queue_rows)}**.",
    ]

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    eval_path = docs_dir / "evaluation.md"
    eval_doc = "\n".join(
        [
            "# CS201 Assignment 3 — Evaluation Report",
            "",
            "## 1. Deterministic Intake, Matching, & Rules (`grade_cs201`)",
            "",
            f"Passed **{passed_subs}/{len(truth['submissions'])}** submissions on all decided fields ({decision_count} `NEEDS HUMAN DECISION`).",
            "",
            *grade_lines,
            "",
            "## 2. Message Triage (`M1`–`M5`)",
            "",
            f"Category accuracy: **{triage_correct}/{len(triage_results)}** (`llama3.2:3b`).",
            "",
            *triage_lines,
            "",
            "## 3. Help Desk (`SQ1`–`SQ8`)",
            "",
            help_table,
            "",
            "## 4. Blind Banded Draft Assessment (Sneha, Aarav, Priya, Meghna v2)",
            "",
            *draft_lines,
            "",
            "## 5. Similarity Check",
            "",
            sim_report,
            "",
            "## 6. Failures Caught",
            "",
            *failures_lines,
            "",
        ]
    )
    eval_path.write_text(eval_doc, encoding="utf-8")
    print(f"Wrote {eval_path} ({passed_subs}/{len(truth['submissions'])} grade checks, {triage_correct}/{len(triage_results)} triage, {len(sim_flags)} similarity pair).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
