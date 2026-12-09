from scripts.run_all import build_feedback_sample_lines, build_failures_section
from submission_desk import feedback
from submission_desk.assess_cs201 import QuestionBandDraft


def _draft(token: str, question_no: int, reason: str) -> QuestionBandDraft:
    return QuestionBandDraft(
        token=token,
        question_no=question_no,
        band="Good",
        evidence_quote="",
        reason=reason,
        confidence=0.9,
        status="draft",
        suggested_marks=20.0,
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


def test_feedback_samples_include_sneha_using_anonymous_token() -> None:
    sneha_drafts = [
        _draft(
            "ab2580a1-full-token",
            2,
            'Code-check facts: {"all_tests_pass": true, "in_place": true}',
        ),
        _draft(
            "ab2580a1-full-token",
            3,
            'Code-check facts: {"all_tests_pass": true, "uses_stack": true}',
        ),
    ]
    summaries = [
        {
            "token": "a8e4887f-first-token",
            "feedback_lines": ("Q1: Existing anonymous sample.",),
        },
        {
            "token": "new-runtime-token",
            "student_id": "CSE/22/019",
            "questions": sneha_drafts,
        },
    ]

    lines = build_feedback_sample_lines(summaries)
    expected_sneha_lines = feedback.build_feedback_lines(sneha_drafts)

    assert lines[:2] == [
        "Anonymous token `a8e4887f`:",
        "- Q1: Existing anonymous sample.",
    ]
    assert lines[3] == "Anonymous token `ab2580a1`:"
    assert lines[4:] == [f"- {line}" for line in expected_sneha_lines]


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
