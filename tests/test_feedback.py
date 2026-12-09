import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import approve
from scripts.build_cs201_runtime import build as build_cs201_runtime
from submission_desk import feedback
from submission_desk.assess_cs201 import QuestionBandDraft, save_band_draft
from submission_desk.feedback import (
    build_class_summary,
    build_feedback_lines,
    get_class_summary,
    get_feedback_draft,
    save_class_summary,
    save_feedback_draft,
)
from submission_desk.orchestrator import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
CS201_PACK = ROOT / "data" / "cs201"


def _draft(
    question_no: int,
    *,
    band: str = "Good",
    reason: str = "",
    status: str = "draft",
    evidence_quote: str = "",
    quote_ok: bool = True,
) -> QuestionBandDraft:
    return QuestionBandDraft(
        token="anonymous-token",
        question_no=question_no,
        band=band,
        evidence_quote=evidence_quote,
        reason=reason,
        confidence=0.9,
        status=status,
        suggested_marks=20.0 if status == "draft" else None,
        quote_ok=quote_ok,
    )


def test_feedback_is_short_and_does_not_copy_student_names(tmp_path) -> None:
    drafts = [
        _draft(
            1,
            evidence_quote="Aarav Banerjee wrote this sentence.",
        ),
        _draft(
            2,
            band="Excellent",
            reason=(
                "Code-check facts: "
                + json.dumps(
                    {
                        "defined": True,
                        "parses": True,
                        "all_tests_pass": True,
                        "in_place": True,
                        "failed_cases": [],
                    }
                )
            ),
        ),
    ]

    lines = build_feedback_lines(drafts)
    save_feedback_draft("anonymous-token", lines, tmp_path / "assessment.sqlite3")

    assert 2 <= len(lines) <= 3
    assert all("Aarav" not in line and "Banerjee" not in line for line in lines)
    assert get_feedback_draft(
        "anonymous-token", tmp_path / "assessment.sqlite3"
    ) == lines


def test_feedback_uses_only_checked_code_facts() -> None:
    drafts = [
        _draft(
            2,
            reason=(
                'Code-check facts: {"defined": true, "parses": true, '
                '"all_tests_pass": true, "in_place": true, "failed_cases": []}'
            ),
        ),
        _draft(
            3,
            band="Partial",
            status="professor_to_check",
            reason=(
                'Code-check facts: {"defined": true, "parses": true, '
                '"all_tests_pass": false, "uses_stack": false, '
                '"failed_cases": ["wrong_nesting"]}'
            ),
        ),
    ]

    lines = build_feedback_lines(drafts)

    assert any(
        "handled empty, single and longer lists and reused the original nodes"
        in line
        for line in lines
    )
    assert any(
        "did not detect a stack" in line
        and "pushing openers and popping on closers" in line
        for line in lines
    )
    assert all("quote-verified" not in line for line in lines)
    assert all("Excellent" not in line and "Partial" not in line for line in lines)


@pytest.mark.parametrize(
    ("band", "status"),
    [
        ("Excellent", "draft"),
        ("Good", "draft"),
        ("Partial", "draft"),
        ("Poor", "professor_to_check"),
        ("unclear", "professor_to_check"),
    ],
)
def test_feedback_example_for_each_band_uses_no_band_label(
    band: str, status: str
) -> None:
    reason = (
        "Deterministic factual checks: linked-list index access claimed O(1)"
        if status == "draft"
        else "answer needs professor review"
    )
    lines = build_feedback_lines(
        [
            _draft(
                1,
                band=band,
                status=status,
                reason=reason,
                evidence_quote="Aarav Banerjee's answer",
            )
        ]
    )

    assert 2 <= len(lines) <= 3
    assert all(band.casefold() not in line.casefold() for line in lines)
    assert all("Aarav" not in line and "Banerjee" not in line for line in lines)
    assert any(
        "A professor will review it before any final mark is decided" in line
        for line in lines
    ) == (status != "draft")


def test_class_summary_counts_code_and_rule_facts(tmp_path) -> None:
    drafts = [
        _draft(
            2,
            band="Good",
            status="professor_to_check",
            reason=(
                'Code-check facts: {"defined": true, "parses": true, '
                '"all_tests_pass": true, "in_place": false, "failed_cases": []}'
            ),
            quote_ok=True,
        ),
        _draft(
            3,
            band="Partial",
            status="professor_to_check",
            reason=(
                'Code-check facts: {"defined": true, "parses": true, '
                '"all_tests_pass": false, "uses_stack": false, "failed_cases": ["all_types"]}'
            ),
            quote_ok=True,
        ),
        _draft(4, status="professor_to_check", reason="space claim does not match the implementation"),
        _draft(1, band="not_answered", status="rule_checked", reason="question not answered"),
    ]

    summary = build_class_summary(drafts, q1_over_limit_count=2)
    save_class_summary(summary, tmp_path / "assessment.sqlite3")

    assert summary == (
        "Answers not reversed in place: 1.",
        "Bracket answers without a detected stack: 1.",
        "Q4 space claims that conflict with code: 1.",
        "Q1 answers over the 200-word limit: 2.",
        "Explicitly unanswered questions: 1.",
    )
    assert get_class_summary(tmp_path / "assessment.sqlite3") == summary


def test_draft_assessment_persists_feedback_for_draft_ready_students(
    tmp_path, capsys, monkeypatch
) -> None:
    runtime_dir = tmp_path / "runtime"
    build_cs201_runtime(CS201_PACK, runtime_dir)
    db_dir = tmp_path / "db"
    db_paths = {
        "identity_db_path": db_dir / "identity.sqlite3",
        "submission_db_path": db_dir / "submissions.sqlite3",
        "assessment_db_path": db_dir / "assessment.sqlite3",
        "review_db_path": db_dir / "review.sqlite3",
        "audit_db_path": db_dir / "audit.sqlite3",
        "trace_path": db_dir / "trace.log",
    }
    results = run_pipeline(runtime_dir, assess_limit=0, **db_paths)
    capsys.readouterr()

    def fake_assess_token(token, rubric, **kwargs):
        draft = replace(_draft(1), token=token)
        save_band_draft(draft, kwargs["assessment_db_path"])
        return [draft]

    monkeypatch.setattr(approve, "assess_blind_token", fake_assess_token)
    drafts = approve.run_cs201_draft_assessment(
        runtime_dir,
        db_dir,
        pipeline_results=results,
    )

    ready_drafts = [item for item in drafts if item["state"] == "draft_ready"]
    assert ready_drafts
    for item in ready_drafts:
        assert 2 <= len(item["feedback_lines"]) <= 3
        assert feedback.get_feedback_draft(
            item["token"], db_dir / "assessment.sqlite3"
        ) == item["feedback_lines"]
    assert feedback.get_class_summary(db_dir / "assessment.sqlite3")
