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
from scripts.grade_cs201_assess import build_report as build_assessment_report
from submission_desk import feedback
from submission_desk.help_agent import format_help_table, run_help_desk
from submission_desk.feedback import get_class_summary
from submission_desk.orchestrator import run_pipeline
from submission_desk.similarity import (
    detect_similarity_from_items,
    format_similarity_report,
)
from submission_desk.triage_agent import triage_messages


def build_failures_section(
    queue_rows,
    triage_results,
    help_outcomes,
    draft_summaries,
    sim_flags,
    pipeline_results,
) -> list[str]:
    """Render observed run outcomes without describing events that did not occur."""
    lines: list[str] = []
    for item_id, kind, reason in queue_rows:
        lines.append(f"- Review queue `{kind}` for `{item_id}`: {reason}")

    for item in triage_results:
        value = item.step.value
        confidence = f"{value.confidence:.2f}" if value is not None else "unavailable"
        category = item.effective_category or (
            value.category if value is not None else "unavailable"
        )
        detail = f"; reason: {item.step.reason}" if item.step.reason else ""
        lines.append(
            f"- Triage `{item.message_id}`: category `{category}`, "
            f"confidence `{confidence}`, status `{item.step.status}`{detail}."
        )

    for outcome in help_outcomes:
        lines.append(
            f"- Help `{outcome.question_id}`: route `{outcome.route}`, "
            f"cited lines `{', '.join(map(str, outcome.cited_lines)) or 'none'}`."
        )

    for summary in draft_summaries:
        for question in summary["questions"]:
            reason = (
                f"; reason: {question.reason.rstrip().rstrip('.')}"
                if question.reason
                else ""
            )
            lines.append(
                f"- Draft token `{question.token[:8]}` Q{question.question_no}: "
                f"status `{question.status}`, confidence `{question.confidence:.2f}`"
                f"{reason}."
            )

    for flag in sim_flags:
        lines.append(
            f"- Similarity flag `{flag.file_a}` / `{flag.file_b}`: "
            f"score `{flag.score:.4f}`, note `{flag.note}`."
        )

    for item in pipeline_results:
        flags = sorted(set(item.flags) | set(item.submission.flags))
        if flags:
            submission_id = item.submission.submission_id
            lines.append(
                f"- Pipeline `{submission_id[:8]}`: flags `{', '.join(flags)}`."
            )

    return lines or ["- No failure events recorded in this run."]


def _deterministic_finding_count(questions) -> int:
    """Count deterministic Q1-Q4 findings recorded on a token's drafts."""
    count = 0
    for question in questions:
        reason = question.reason or ""
        if question.question_no == 1 and reason.startswith(
            "Deterministic factual checks: "
        ):
            items = reason.removeprefix("Deterministic factual checks: ").split(", ")
            count += sum(1 for item in items if item.strip())
        elif question.question_no in {2, 3}:
            facts = feedback._code_facts(question)
            if facts is not None:
                failed_cases = facts.get("failed_cases") or ()
                count += len(failed_cases)
                count += int(facts.get("in_place") is False)
                count += int(facts.get("uses_stack") is False)
                count += int(facts.get("defined") is False)
                count += int(
                    bool(facts.get("timed_out")) and "timeout" not in failed_cases
                )
        elif question.question_no == 4 and "space claim does not match" in reason:
            count += 1
    return count


def _sample_b_rank(index: int, item: dict) -> tuple[int, int, int, int]:
    """Rank candidates for sample B by professor_to_check drafts and findings."""
    questions = item.get("questions") or ()
    prof_checks = sum(
        1 for question in questions if question.status == "professor_to_check"
    )
    findings = _deterministic_finding_count(questions)
    return (prof_checks + findings, prof_checks, findings, -index)


def _render_sample_lines(item: dict) -> list[str]:
    """Render one anonymous feedback sample labeled with its actual 8-char token."""
    questions = item.get("questions") or ()
    q1_over = bool((item.get("q1_penalty") or 0) > 0)
    sample_lines = (
        feedback.build_feedback_lines(questions, q1_over_200_words=q1_over)
        if questions
        else (item.get("feedback_lines") or ())
    )
    return [
        f"Anonymous token `{item['token'][:8]}`:",
        *[f"- {line}" for line in sample_lines],
    ]


def build_feedback_sample_lines(draft_summaries: list[dict]) -> list[str]:
    """Pick sample A (all draft) and sample B (most checks/findings) by rule."""
    sample_a = next(
        (
            item
            for item in draft_summaries
            if item.get("questions")
            and all(question.status == "draft" for question in item["questions"])
        ),
        None,
    )
    sample_a_token = sample_a["token"] if sample_a is not None else None

    remaining_for_b = [
        (index, item)
        for index, item in enumerate(draft_summaries)
        if item.get("questions") and item.get("token") != sample_a_token
    ]
    sample_b = (
        max(
            remaining_for_b,
            key=lambda pair: _sample_b_rank(pair[0], pair[1]),
        )[1]
        if remaining_for_b
        else None
    )

    if sample_a is None and sample_b is None:
        fallback = next(
            (item for item in draft_summaries if item.get("feedback_lines")),
            None,
        )
        return (
            _render_sample_lines(fallback)
            if fallback is not None
            else ["No token-only feedback sample was recorded."]
        )

    lines: list[str] = []
    for sample in (sample_a, sample_b):
        if sample is None:
            continue
        if lines:
            lines.append("")
        lines.extend(_render_sample_lines(sample))
    return lines


def _triage_student_matches(actual: str | None, expected: str | None) -> bool:
    if expected is None:
        return actual is None
    if not actual:
        return False
    norm_actual = " ".join(actual.split()).casefold()
    norm_expected = " ".join(expected.split()).casefold()
    return norm_actual == norm_expected or norm_expected in norm_actual


def _count_reference_table_passes(assessment_report: str) -> tuple[int, int, int, int]:
    """Count PASS/total rows in section 7's assessor and help reference tables."""
    section: str | None = None
    assessor_passed = 0
    assessor_total = 0
    help_passed = 0
    help_total = 0
    for raw_line in assessment_report.splitlines():
        line = raw_line.strip()
        if line.startswith("| Assessment |"):
            section = "assessor"
            continue
        if line.startswith("| Help question |"):
            section = "help"
            continue
        if not line.startswith("|"):
            if line:
                section = None
            continue
        if line.startswith("|---"):
            continue
        is_pass = line.endswith("| PASS |")
        if section == "assessor":
            assessor_total += 1
            assessor_passed += int(is_pass)
        elif section == "help":
            help_total += 1
            help_passed += int(is_pass)
    return assessor_passed, assessor_total, help_passed, help_total


def build_scores_at_a_glance_lines(
    *,
    passed_subs: int,
    total_subs: int,
    decision_count: int,
    triage_correct: int,
    triage_student_correct: int,
    triage_total: int,
    student_count: int,
    assessment_report: str,
) -> list[str]:
    """Build the top-of-report 'Scores at a glance' table from this run's results."""
    assessor_passed, assessor_total, help_passed, help_total = (
        _count_reference_table_passes(assessment_report)
    )
    combined_passed = assessor_passed + help_passed
    combined_total = assessor_total + help_total
    return [
        "## Scores at a glance",
        "",
        "| What it measures | Score |",
        "|---|---|",
        f"| Intake, matching and rules vs my answer key | {passed_subs} of {total_subs} submissions pass all decided fields ({decision_count} fields left to a human) |",
        f"| Message triage | category {triage_correct} of {triage_total}; student name {triage_student_correct} of {triage_total} |",
        f"| Help desk | {help_passed} of {help_total} cite the expected line or route |",
        f"| Assessor reference | {assessor_passed} of {assessor_total} ({student_count} students) |",
        f"| Combined reference line | {combined_passed} of {combined_total} (assessor + help desk), as printed in section 7 |",
        "",
        "The answer key and reference marks were written by me from the official pack, not supplied by the company.",
    ]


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
    triage_student_correct = 0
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
        expected_entry = exp_triage[item.message_id]
        exp_cat = expected_entry["category"]
        matched = cat == exp_cat
        if matched:
            triage_correct += 1
        if _triage_student_matches(
            student, expected_entry.get("student_name_as_written")
        ):
            triage_student_correct += 1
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
    assessment_report = build_assessment_report(draft_summaries, help_outcomes)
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

    failures_lines = build_failures_section(
        queue_rows,
        triage_results,
        help_outcomes,
        draft_summaries,
        sim_flags,
        pipeline_results,
    )

    class_summary = get_class_summary(ass_db)
    feedback_lines = build_feedback_sample_lines(draft_summaries)
    class_summary_lines = (
        [f"- {line}" for line in class_summary]
        if class_summary
        else ["- No class summary was recorded."]
    )

    scores_lines = build_scores_at_a_glance_lines(
        passed_subs=passed_subs,
        total_subs=len(truth["submissions"]),
        decision_count=decision_count,
        triage_correct=triage_correct,
        triage_student_correct=triage_student_correct,
        triage_total=len(triage_results),
        student_count=len(draft_summaries),
        assessment_report=assessment_report,
    )

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    eval_path = docs_dir / "evaluation.md"
    eval_doc = "\n".join(
        [
            "# CS201 Assignment 3 — Evaluation Report",
            "",
            *scores_lines,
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
            "Names are joined for this table only after assessment; the assessor never sees them.",
            "",
            *draft_lines,
            "",
            "## 5. Similarity Check",
            "",
            sim_report,
            "",
            "## 6. Failures Caught and Run Outcomes",
            "",
            *failures_lines,
            "",
            "## 7. Assessor and Help Reference Evaluation",
            "",
            assessment_report,
            "",
            "## 8. Anonymous Feedback Sample and Class Summary",
            "",
            *feedback_lines,
            "",
            "Class summary:",
            *class_summary_lines,
            "",
        ]
    )
    eval_path.write_text(eval_doc, encoding="utf-8")
    print(f"Wrote {eval_path} ({passed_subs}/{len(truth['submissions'])} grade checks, {triage_correct}/{len(triage_results)} triage, {len(sim_flags)} similarity pair).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
