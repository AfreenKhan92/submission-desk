"""Focused tests for anonymous, fail-closed draft assessment."""

import ast
import csv
import sqlite3
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import BaseModel

from submission_desk import assessment_store, assessor
from submission_desk.blind_export import split_answer_text
from submission_desk.orchestrator import run_pipeline
from submission_desk.rubric import (
    Criterion,
    RubricQuestion,
    load_rubric,
    score_question,
)
from submission_desk.schemas import BlindAnswer, Student

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"


def _judgment(verdict: str, quote: str = "") -> assessor.CriterionJudgment:
    return assessor.CriterionJudgment(verdict=verdict, quote=quote)


def _question(
    criteria: list[Criterion] | None = None,
) -> RubricQuestion:
    return RubricQuestion(
        question_no=1,
        question_text="Explain a relation and tuple.",
        max_marks=10,
        criteria=criteria
        or [Criterion(criterion_id="accuracy", description="Correct concepts.", weight=1)],
    )


def test_fake_met_quote_not_found_becomes_unclear(tmp_path: Path, monkeypatch) -> None:
    """A model cannot establish a met verdict with invented evidence."""
    ask = Mock(
        side_effect=[
            _judgment("met", "invented evidence"),
            _judgment("met", "invented evidence"),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)

    result = assessor.assess_criterion(
        "token-fake-quote",
        1,
        _question().criteria[0],
        "A relation contains tuples.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.verdict == "unclear"
    assert result.status == "professor_to_check"
    assert result.reason == "quote not found in answer"


def test_disagreeing_passes_make_question_unscored(tmp_path: Path, monkeypatch) -> None:
    """Conflicting model passes require review rather than yielding zero."""
    ask = Mock(
        side_effect=[
            _judgment("met", "A relation contains tuples."),
            _judgment("not_met"),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = _question()
    answer = BlindAnswer(
        token="token-disagreement",
        question_no=1,
        answer_text="A relation contains tuples.",
        status="answered",
    )

    result = assessor.assess_question(
        answer.token,
        question,
        answer,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.score is None
    assert result.status == "professor_to_check"
    assert result.criteria[0].verdict == "unclear"
    assert result.criteria[0].reason == "two-pass disagreement"
    assert result.criteria[0].quote == "A relation contains tuples."


def test_invalid_output_twice_returns_unclear_without_crashing(
    tmp_path: Path, monkeypatch
) -> None:
    """The client's two invalid responses are recorded as an unclear criterion."""
    raw_outputs = Mock(
        side_effect=[
            '{"verdict":"invalid","quote":""}',
            '{"verdict":"invalid","quote":""}',
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "_request_output", raw_outputs)

    result = assessor.assess_criterion(
        "token-invalid",
        1,
        _question().criteria[0],
        "A relation contains tuples.",
        question_text="Explain a relation and tuple.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert raw_outputs.call_count == 2
    assert result.verdict == "unclear"
    assert result.status == "professor_to_check"
    assert "LLMOutputError" in (result.reason or "")
    assert result.pass1 is None
    assert result.pass2 is None


def test_not_answered_question_06_q3_is_zero_without_model_call(
    tmp_path: Path, monkeypatch
) -> None:
    """The deterministic blank-answer rule bypasses the model."""
    ask = Mock()
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = load_rubric(SAMPLE_DIR / "assignment.json").questions[2]
    answer = BlindAnswer(
        token="token-skip-q3",
        question_no=3,
        answer_text="",
        status="not_answered",
    )

    result = assessor.assess_question(answer.token, question, answer)

    assert result.score == 0
    assert result.evidence == "question not answered (rule check)"
    ask.assert_not_called()


def test_unknown_question_11_needs_professor_without_model_call(
    monkeypatch,
) -> None:
    """Unreadable OCR cannot become a model-generated low mark."""
    ask = Mock()
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = load_rubric(SAMPLE_DIR / "assignment.json").questions[0]
    answer = BlindAnswer(
        token="token-unknown-11",
        question_no=1,
        answer_text="",
        status="unknown",
    )

    result = assessor.assess_question(answer.token, question, answer)

    assert result.score is None
    assert result.status == "professor_to_check"
    ask.assert_not_called()


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        (["met", "met", "met"], 10),
        (["not_met", "not_met", "not_met"], 0),
        (["met", "not_met", "met"], 7),
        (["met", "unclear", "met"], None),
    ],
)
def test_weighted_score_arithmetic(verdicts: list[str], expected: float | None) -> None:
    """Marks are computed from weighted verdicts and any unclear blocks scoring."""
    question = RubricQuestion(
        question_no=1,
        question_text="Question",
        max_marks=10,
        criteria=[
            Criterion(criterion_id="a", description="A", weight=0.5),
            Criterion(criterion_id="b", description="B", weight=0.3),
            Criterion(criterion_id="c", description="C", weight=0.2),
        ],
    )
    results = [
        SimpleNamespace(criterion_id=criterion.criterion_id, verdict=verdict)
        for criterion, verdict in zip(question.criteria, verdicts, strict=True)
    ]

    score = score_question(question, results)

    if expected is None:
        assert score is None
    else:
        assert score == pytest.approx(expected)


def test_long_answer_retrieval_selects_evidence_paragraph() -> None:
    """Long answers prioritize paragraphs with words from the criterion."""
    distractors = ["distractor content " * 60 for _ in range(3)]
    evidence = (
        "Transaction atomicity ensures all operations commit or roll back together. "
        + "details "
        * 55
    ).strip()
    answer = "\n\n".join([*distractors, evidence])

    selected = assessor.retrieve_paragraphs(
        answer, "transaction atomicity operations roll back"
    )

    assert len(answer.split()) > 400
    assert len(selected) == 3
    assert evidence in selected
    assert distractors[2] not in selected


def test_assessor_and_rubric_imports_preserve_blind_boundary() -> None:
    """Neither assessment module may reach identity or review queue APIs."""
    forbidden = {
        "identity_store",
        "Student",
        "_read_class_list",
        "load_class_list",
        "review_queue",
    }
    for module in (assessor, __import__("submission_desk.rubric", fromlist=["rubric"])):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported_modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        imported_modules.update(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )
        imported_names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        referenced_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        assert not any(
            forbidden_name in module_name
            for module_name in imported_modules
            for forbidden_name in forbidden
        )
        assert not forbidden & (imported_names | referenced_names)


def test_cached_criterion_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    """Identical answer content reuses its row without repeating model calls."""
    ask = Mock(
        side_effect=[
            _judgment("met", "A relation contains tuples."),
            _judgment("met", "A relation contains tuples."),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    db_path = tmp_path / "assessment.sqlite3"
    criterion = _question().criteria[0]
    arguments = (
        "token-cache",
        1,
        criterion,
        "A relation contains tuples.",
    )
    options = {
        "question_text": "Explain a relation and tuple.",
        "assessment_db_path": db_path,
    }

    first = assessor.assess_criterion(*arguments, **options)
    second = assessor.assess_criterion(*arguments, **options)

    assert first == second
    assert ask.call_count == 2
    assert len(assessment_store.assessment_results_for_token("token-cache", db_path)) == 1


def test_submission_10_prompt_contains_no_identity_fields(
    tmp_path: Path, monkeypatch
) -> None:
    """Only scrubbed answer text and rubric content are sent for sample 10."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for filename in (
        "assignment.json",
        "class_list.csv",
        "extensions.json",
        "course_notes.md",
    ):
        shutil.copy2(SAMPLE_DIR / filename, sample_dir / filename)
    for filename in ("10_name_in_answer.txt", "10_name_in_answer.meta.json"):
        shutil.copy2(SAMPLE_DIR / "submissions" / filename, submissions_dir / filename)

    prompts: list[str] = []

    def fake_ask(prompt: str, _schema: type[BaseModel], system: str | None = None):
        prompts.append(prompt + (system or ""))
        return _judgment("unclear")

    monkeypatch.setattr(assessor.llm_client, "ask_structured", fake_ask)
    paths = {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }

    results = run_pipeline(sample_dir, assess_limit=1, **paths)

    with (sample_dir / "class_list.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        roster = [Student.model_validate(row) for row in csv.DictReader(stream)]
    student = next(
        student
        for student in roster
        if student.student_id == results[0].submission.student_id.value
    )
    assert prompts
    assert all(
        value.casefold() not in prompt.casefold()
        for prompt in prompts
        for value in (
            student.name,
            student.gender,
            student.roll,
            student.email,
            "10_name_in_answer.txt",
        )
    )
    assert results[0].submission.state.value == "draft_ready"
    with sqlite3.connect(paths["review_db_path"]) as connection:
        review_count = connection.execute(
            "SELECT COUNT(*) FROM review_queue WHERE kind = 'assessment_check'"
        ).fetchone()[0]
    assert review_count == 12


@pytest.mark.integration
def test_real_ollama_clear_met_and_not_met_verdicts(
    tmp_path: Path,
) -> None:
    """Print real model verdicts for sample answer evidence and an absent claim."""
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=2.0).raise_for_status()
    except httpx.HTTPError as error:
        pytest.skip(f"Local Ollama is not reachable: {error}")

    rubric = load_rubric(SAMPLE_DIR / "assignment.json")
    sample_text = (
        SAMPLE_DIR / "submissions" / "01_regular_portal.txt"
    ).read_text(encoding="utf-8")
    answer = split_answer_text(sample_text)[1]
    met_criterion = Criterion(
        criterion_id="sample_explicit_definition",
        description=(
            "States that a relation has named attributes and contains tuples."
        ),
        weight=1,
    )
    not_met = Criterion(
        criterion_id="sample_absent_claim",
        description="The answer states that a tuple is a telephone number.",
        weight=1,
    )
    met_result = assessor.assess_criterion(
        "integration-sample-met",
        1,
        met_criterion,
        answer,
        question_text=rubric.questions[0].question_text,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )
    not_met_result = assessor.assess_criterion(
        "integration-sample-not-met",
        1,
        not_met,
        answer,
        question_text=rubric.questions[0].question_text,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    print(f"sample clear-met verdict: {met_result.verdict}")
    print(f"sample clear-not-met verdict: {not_met_result.verdict}")
    assert met_result.verdict == "met"
    assert not_met_result.verdict == "not_met"
