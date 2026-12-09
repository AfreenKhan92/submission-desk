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


def test_q1_feedback_is_deterministic_and_q3_failure_line_is_plain_english() -> None:
    q1_clean = build_feedback_lines(
        [_draft(1, reason="Model commentary mentions confidence, band, quote, method.")]
    )
    assert (
        q1_clean[0]
        == "Q1: We found no factual errors in your comparison of linked lists and "
        "arrays, and you stayed within the word limit. Nicely done."
    )

    q1_over = build_feedback_lines(
        [_draft(1, reason="Clear comparison.")],
        q1_over_200_words=True,
    )
    assert "stayed within the word limit" not in q1_over[0]
    assert "200-word limit" in q1_over[0]

    q1_held = build_feedback_lines(
        [_draft(1, status="professor_to_check", quote_ok=False, reason="unclear")]
    )
    assert (
        q1_held[0]
        == "Q1: Thank you for submitting your answer. A professor will review "
        "it before any final mark is decided."
    )

    q1_finding = build_feedback_lines(
        [_draft(1, reason="Deterministic factual checks: linked-list index access claimed O(1)")]
    )
    assert "linked-list index access is O(1)" in q1_finding[0]

    q3_failed = build_feedback_lines(
        [
            _draft(
                3,
                band="Partial",
                status="professor_to_check",
                reason=(
                    'Code-check facts: {"defined": true, "parses": true, '
                    '"all_tests_pass": false, "uses_stack": true, '
                    '"failed_cases": ["wrong_nesting", "wrong_closer"]}'
                ),
            )
        ]
    )
    assert (
        q3_failed[0]
        == "Q3: Your checker used a stack but did not pass the cases with nested "
        "brackets or closers that do not match their opener; compare each "
        "closer with the opener at the top."
    )


def test_no_banned_words_in_cs201_run_feedback_drafts(tmp_path, capsys) -> None:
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

    calls = {"q1": 0}

    def fake_ask(prompt: str, schema, system: str = "", **kwargs):
        marker = "):\n"
        answer_text = prompt.split(marker, 1)[1].strip() if marker in prompt else ""
        first_line = answer_text.splitlines()[0].strip() if answer_text else "answer"
        if "Question Q1" in prompt:
            calls["q1"] += 1
            if calls["q1"] == 1:
                return json.dumps(
                    {
                        "band": "unclear",
                        "evidence_quote": first_line[:60],
                        "reason": "Model low confidence with quote and method.",
                        "confidence": 0.4,
                    }
                )
        return json.dumps(
            {
                "band": "Good",
                "evidence_quote": first_line[:60],
                "reason": "Model assessment note with quote and method.",
                "confidence": 0.9,
            }
        )

    drafts = approve.run_cs201_draft_assessment(
        runtime_dir,
        db_dir,
        pipeline_results=results,
        ask_fn=fake_ask,
    )

    assert drafts
    for item in drafts:
        q1_over = (item.get("q1_penalty") or 0) > 0
        lines = item["feedback_lines"]
        assert lines
        for line in lines:
            assert feedback.find_banned_feedback_words(line) == ()
        for question in item["questions"]:
            per_question_lines = build_feedback_lines(
                [question], q1_over_200_words=q1_over
            )
            for line in per_question_lines:
                assert feedback.find_banned_feedback_words(line) == ()
