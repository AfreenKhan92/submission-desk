import re
from pathlib import Path

from scripts.run_all import (
    build_feedback_sample_lines,
    build_failures_section,
    build_scores_at_a_glance_lines,
)
from submission_desk import feedback
from submission_desk.assess_cs201 import QuestionBandDraft


def _draft(
    token: str,
    question_no: int,
    reason: str,
    *,
    status: str = "draft",
) -> QuestionBandDraft:
    return QuestionBandDraft(
        token=token,
        question_no=question_no,
        band="Good",
        evidence_quote="",
        reason=reason,
        confidence=0.9,
        status=status,
        suggested_marks=20.0 if status == "draft" else None,
        quote_ok=True,
    )


def test_empty_run_report_does_not_claim_unobserved_events() -> None:
    report_lines = build_failures_section(
        queue_rows=[],
        triage_results=[],
        help_outcomes=[],
        draft_summaries=[],
        sim_flags=[],
        pipeline_results=[],
    )

    report = "\n".join(report_lines)
    assert report == "- No failure events recorded in this run."
    assert "Triage `M5`" not in report
    assert "Aarav `Q1`" not in report
    assert "Sneha `Q4`" not in report


def test_model_unavailable_is_visible_in_failure_report() -> None:
    report_lines = build_failures_section(
        queue_rows=[
            ("submission:triage:model_failure", "model_failure", "model unavailable")
        ],
        triage_results=[],
        help_outcomes=[],
        draft_summaries=[],
        sim_flags=[],
        pipeline_results=[],
    )

    assert report_lines == [
        "- Review queue `model_failure` for `submission:triage:model_failure`: "
        "model unavailable"
    ]


def test_feedback_samples_pick_by_rule_match_section6_and_translate_check_names() -> None:
    all_draft_token = "5d515b02-all-draft"
    most_findings_token = "25a9314c-most-findings"
    other_token = "88d6ac43-other"

    summaries = [
        {
            "token": other_token,
            "questions": [
                _draft(other_token, 1, "unclear quote", status="professor_to_check"),
                _draft(
                    other_token,
                    2,
                    'Code-check facts: {"all_tests_pass": true, "in_place": true}',
                ),
            ],
        },
        {
            "token": all_draft_token,
            "questions": [
                _draft(all_draft_token, 1, "Clear comparison."),
                _draft(
                    all_draft_token,
                    2,
                    'Code-check facts: {"all_tests_pass": true, "in_place": true}',
                ),
                _draft(
                    all_draft_token,
                    3,
                    'Code-check facts: {"all_tests_pass": true, "uses_stack": true}',
                ),
            ],
        },
        {
            "token": most_findings_token,
            "questions": [
                _draft(
                    most_findings_token,
                    1,
                    "Deterministic factual checks: linked-list index access claimed O(1)",
                ),
                _draft(
                    most_findings_token,
                    2,
                    'Code-check facts: {"all_tests_pass": false, "timed_out": true, "failed_cases": ["timeout"]}',
                    status="professor_to_check",
                ),
                _draft(
                    most_findings_token,
                    3,
                    'Code-check facts: {"all_tests_pass": false, "uses_stack": true, "failed_cases": ["wrong_nesting", "wrong_closer"]}',
                    status="professor_to_check",
                ),
            ],
        },
    ]

    section6_text = "\n".join(
        build_failures_section(
            queue_rows=[],
            triage_results=[],
            help_outcomes=[],
            draft_summaries=summaries,
            sim_flags=[],
            pipeline_results=[],
        )
    )
    section8_text = "\n".join(build_feedback_sample_lines(summaries))

    printed_tokens = re.findall(r"Anonymous token `([0-9a-f]+)`:", section8_text)
    assert printed_tokens == ["5d515b02", "25a9314c"]
    assert "ab2580a1" not in section8_text
    for token in printed_tokens:
        assert f"Draft token `{token}`" in section6_text

    assert "did not finish in time" in section8_text
    assert (
        "Q3: Your checker used a stack but did not pass the cases with nested "
        "brackets or closers that do not match their opener; compare each "
        "closer with the opener at the top."
    ) in section8_text
    for raw_name in feedback.RAW_CHECK_NAMES:
        assert raw_name not in section8_text
    assert feedback.find_banned_feedback_words(section8_text) == ()


def test_generated_evaluation_section8_tokens_in_section6_and_no_raw_checks() -> None:
    eval_path = Path(__file__).resolve().parents[1] / "docs" / "evaluation.md"
    if not eval_path.is_file():
        return
    content = eval_path.read_text(encoding="utf-8")
    sec6_start = content.index("## 6.")
    sec7_start = content.index("## 7.")
    sec8_start = content.index("## 8.")
    section6 = content[sec6_start:sec7_start]
    section8 = content[sec8_start:]

    printed_tokens = re.findall(r"Anonymous token `([^`]+)`:", section8)
    assert len(printed_tokens) == 2
    for token in printed_tokens:
        assert f"Draft token `{token}`" in section6
    for raw_name in feedback.RAW_CHECK_NAMES:
        assert raw_name not in section8
    assert feedback.find_banned_feedback_words(section8) == ()


def test_draft_reason_does_not_end_with_duplicate_period() -> None:
    question = _draft("12345678-full-token", 4, "A checked reason..")
    summary = {"questions": [question]}

    lines = build_failures_section(
        queue_rows=[],
        triage_results=[],
        help_outcomes=[],
        draft_summaries=[summary],
        sim_flags=[],
        pipeline_results=[],
    )

    assert lines == [
        "- Draft token `12345678` Q4: status `draft`, confidence `0.90`; "
        "reason: A checked reason."
    ]


def test_scores_at_a_glance_uses_dynamic_run_counts() -> None:
    report = "\n".join(
        [
            "| Assessment | Question | Expected band(s) | Actual band/status | Result |",
            "|---|---:|---|---|---|",
            "| Sneha | Q1 | Partial | Partial/draft | PASS |",
            "| Aarav | Q1 | Good | unclear/professor_to_check | FAIL (expected Good; got unclear) |",
            "",
            "| Help question | Expected route/content | Actual route/content | Result |",
            "|---|---|---|---|",
            "| SQ1 | answered | answered | PASS |",
            "| SQ2 | answered | answered | PASS |",
            "| SQ3 | answered | TA | FAIL (expected answered; got TA) |",
            "",
            "Overall reference agreement: **3/5 (60.0%)**.",
        ]
    )
    lines = build_scores_at_a_glance_lines(
        passed_subs=10,
        total_subs=12,
        decision_count=3,
        triage_correct=4,
        triage_student_correct=2,
        triage_total=5,
        student_count=4,
        assessment_report=report,
    )
    text = "\n".join(lines)
    assert "## Scores at a glance" in lines[0]
    assert "| 10 of 12 submissions pass all decided fields (3 fields left to a human) |" in text
    assert "| category 4 of 5; student name 2 of 5 |" in text
    assert "| 2 of 3 cite the expected line or route |" in text
    assert "| 1 of 2 (4 students) |" in text
    assert "| 3 of 5 (assessor + help desk), as printed in section 7 |" in text
    assert (
        "The answer key and reference marks were written by me from the official pack, "
        "not supplied by the company."
    ) in lines


def test_generated_evaluation_starts_with_scores_and_matches_section7() -> None:
    eval_path = Path(__file__).resolve().parents[1] / "docs" / "evaluation.md"
    if not eval_path.is_file():
        return
    content = eval_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert lines[0] == "# CS201 Assignment 3 — Evaluation Report"
    assert lines[2] == "## Scores at a glance"
    assert lines[4] == "| What it measures | Score |"
    sec1_idx = lines.index("## 1. Deterministic Intake, Matching, & Rules (`grade_cs201`)")
    top_block = "\n".join(lines[:sec1_idx])
    assert (
        "The answer key and reference marks were written by me from the official pack, "
        "not supplied by the company."
    ) in top_block

    combined_match = re.search(
        r"\|\s*Combined reference line\s*\|\s*(\d+) of (\d+) \(assessor \+ help desk\), as printed in section 7\s*\|",
        top_block,
    )
    assert combined_match is not None

    sec7_start = content.index("## 7.")
    sec8_start = content.index("## 8.")
    section7 = content[sec7_start:sec8_start]
    sec7_match = re.search(
        r"Overall reference agreement:\s*\*\*(\d+)/(\d+)\s*\(",
        section7,
    )
    assert sec7_match is not None
    assert (combined_match.group(1), combined_match.group(2)) == (
        sec7_match.group(1),
        sec7_match.group(2),
    )
