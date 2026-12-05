"""Focused tests for anonymous, fail-closed draft assessment."""

import ast
import csv
import hashlib
import sqlite3
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from submission_desk import assessment_store, assessor
from submission_desk.blind_export import split_answer_text
from submission_desk.orchestrator import run_pipeline
from submission_desk.rubric import (
    Criterion,
    RubricQuestion,
    load_rubric,
    summarize_question,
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
        or [
            Criterion(
                criterion_id="accuracy",
                description="Does the answer state correct concepts?",
                weight=1,
                accepted_phrases=["relation and tuple", "row of values"],
            )
        ],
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
        "The data is organized structurally.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.verdict == "unclear"
    assert result.status == "professor_to_check"
    assert result.quote is None
    assert result.reason == "quote not found in answer"


def test_phrase_miss_asks_model_and_never_returns_not_met(
    tmp_path: Path, monkeypatch
) -> None:
    """A missing hint delegates; model not_met is stored as no_evidence."""
    ask = Mock(
        side_effect=[
            _judgment("not_met"),
            _judgment("not_met"),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    db_path = tmp_path / "assessment.sqlite3"

    result = assessor.assess_criterion(
        "token-not-met-quote",
        1,
        _question().criteria[0],
        "An unrelated answer without the accepted concepts.",
        assessment_db_path=db_path,
    )

    assert result.verdict == "no_evidence"
    assert result.quote is None
    assert result.pass1 == "no_evidence"
    assert result.pass2 == "no_evidence"
    assert result.reason == "model returned not_met; professor to check"
    assert ask.call_count == 2
    rerun = assessor.assess_criterion(
        "token-not-met-quote",
        1,
        _question().criteria[0],
        "An unrelated answer without the accepted concepts.",
        assessment_db_path=db_path,
    )
    assert rerun == result
    stored = assessment_store.assessment_results_for_token(
        "token-not-met-quote", db_path
    )
    assert len(stored) == 1
    assert stored[0].quote is None


def test_legacy_model_not_met_cache_is_replaced_by_phrase_hit(
    tmp_path: Path, monkeypatch
) -> None:
    """A confirmed phrase supersedes legacy model not_met cache data."""
    answer_text = "A relation and tuple are related concepts."
    criterion = _question().criteria[0]
    answer_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    db_path = tmp_path / "assessment.sqlite3"
    assessment_store.save_assessment_result(
        assessment_store.AssessmentCriterionRecord(
            token="token-legacy-cache",
            question_no=1,
            criterion_id=criterion.criterion_id,
            verdict="not_met",
            quote=None,
            pass1="not_met",
            pass2="not_met",
            status="assessed",
            reason=None,
            answer_hash=answer_hash,
        ),
        db_path,
    )
    ask = Mock()
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)

    result = assessor.assess_criterion(
        "token-legacy-cache",
        1,
        criterion,
        answer_text,
        question_text="Explain a relation and tuple.",
        assessment_db_path=db_path,
    )

    assert result.verdict == "met"
    assert result.quote == "relation and tuple"
    assert result.reason == "accepted phrase found"
    ask.assert_not_called()


def test_stemmed_accepted_phrase_confirms_with_exact_matched_text(
    tmp_path: Path, monkeypatch
) -> None:
    """A stemmed hint short-circuits and preserves the exact answer substring."""
    ask = Mock(side_effect=lambda *_args, **_kwargs: _judgment("not_met"))
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)

    result = assessor.assess_criterion(
        "token-stemmed-phrase",
        1,
        _question().criteria[0],
        "A relation has attribute and tuple.",
        question_text="Explain a relation and tuple.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.verdict == "met"
    assert result.quote == "relation has attribute and tuple"
    assert result.reason == "accepted phrase found"
    ask.assert_not_called()


@pytest.mark.parametrize(
    "answer_text",
    [
        "The answer does not say relation has tuples.",
        "There is no claim that relation has tuples.",
        "The answer never claims relation has tuples.",
        "The answer proceeds without stating relation has tuples.",
    ],
)
def test_negated_accepted_phrase_does_not_short_circuit(
    answer_text: str, tmp_path: Path, monkeypatch
) -> None:
    """Any nearby negator sends an otherwise matching phrase to the model."""
    ask = Mock(
        side_effect=[
            _judgment("not_met"),
            _judgment("not_met"),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    criterion = Criterion(
        criterion_id="negated",
        description="Does the answer state a relation has tuples?",
        weight=1,
        accepted_phrases=[
            "relation has tuples",
            "relation contains tuples",
            "tuple attributes",
        ],
    )

    result = assessor.assess_criterion(
        "token-negated",
        1,
        criterion,
        answer_text,
        question_text="Explain a relation.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.verdict == "no_evidence"
    assert result.reason == "model returned not_met; professor to check"
    assert ask.call_count == 2


def test_disagreeing_passes_make_question_unscored(tmp_path: Path, monkeypatch) -> None:
    """Conflicting model passes require review rather than yielding zero."""
    ask = Mock(
        side_effect=[
            _judgment("met", "A relation does not have tuples."),
            assessor.CriterionJudgment.model_construct(
                verdict="not_met", quote=None
            ),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = _question()
    answer = BlindAnswer(
        token="token-disagreement",
        question_no=1,
        answer_text="A relation does not have tuples.",
        status="answered",
    )

    result = assessor.assess_question(
        answer.token,
        question,
        answer,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.status == "professor_to_check"
    assert result.open_criteria == ("accuracy",)
    assert result.criteria[0].verdict == "unclear"
    assert result.criteria[0].reason == "two-pass disagreement"
    assert result.criteria[0].quote is None


def test_invalid_output_twice_returns_unclear_without_crashing(
    tmp_path: Path, monkeypatch
) -> None:
    """The client's two invalid responses are recorded as an unclear criterion."""
    raw_outputs = Mock(
        side_effect=[
            '{"verdict":"unknown","quote":null}',
            '{"verdict":"unknown","quote":null}',
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "_request_output", raw_outputs)

    result = assessor.assess_criterion(
        "token-invalid",
        1,
        _question().criteria[0],
        "The answer uses different wording.",
        question_text="Explain a relation and tuple.",
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert raw_outputs.call_count == 2
    assert result.verdict == "unclear"
    assert result.status == "professor_to_check"
    assert "LLMOutputError" in (result.reason or "")
    assert result.pass1 == "invalid"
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

    assert result.rule_check_score == 0
    assert result.evidence == "question not answered (rule check)"
    ask.assert_not_called()


def test_unknown_question_11_needs_professor_without_model_call(
    tmp_path: Path, monkeypatch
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

    result = assessor.assess_question(
        answer.token,
        question,
        answer,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.rule_check_score is None
    assert result.status == "professor_to_check"
    ask.assert_not_called()


@pytest.mark.parametrize(
    ("verdicts", "expected_points", "expected_open"),
    [
        (["met", "met", "met"], 1.0, ()),
        (["no_evidence", "no_evidence", "no_evidence"], 0.0, ("a", "b", "c")),
        (["met", "no_evidence", "met"], 0.7, ("b",)),
        (["met", "unclear", "met"], 0.7, ("b",)),
    ],
)
def test_confirmed_weight_and_open_criteria(
    verdicts: list[str],
    expected_points: float,
    expected_open: tuple[str, ...],
) -> None:
    """Draft output totals confirmed weights and lists every unresolved criterion."""
    question = RubricQuestion(
        question_no=1,
        question_text="Question",
        max_marks=10,
        criteria=[
            Criterion(
                criterion_id="a",
                description="Does answer meet A?",
                weight=0.5,
                accepted_phrases=["a concept", "the A phrase"],
            ),
            Criterion(
                criterion_id="b",
                description="Does answer meet B?",
                weight=0.3,
                accepted_phrases=["b concept", "the B phrase"],
            ),
            Criterion(
                criterion_id="c",
                description="Does answer meet C?",
                weight=0.2,
                accepted_phrases=["c concept", "the C phrase"],
            ),
        ],
    )
    results = [
        SimpleNamespace(criterion_id=criterion.criterion_id, verdict=verdict)
        for criterion, verdict in zip(question.criteria, verdicts, strict=True)
    ]

    draft = summarize_question(question, results)

    assert draft.confirmed_points == pytest.approx(expected_points)
    assert draft.available_points == pytest.approx(1.0)
    assert draft.open_criteria == expected_open


def test_professor_criterion_is_not_sent_and_draft_has_open_criteria(
    tmp_path: Path, monkeypatch
) -> None:
    """Only objective criteria are automated; subjective criteria stay pending."""
    ask = Mock(
        side_effect=[
            _judgment("met", "A relation contains tuples."),
            _judgment("met", "A relation contains tuples."),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = _question(
        [
            Criterion(
                criterion_id="accuracy",
                description="Does the answer state that a relation has tuples?",
                weight=0.8,
                accepted_phrases=["relation has tuples", "contains tuples"],
            ),
            Criterion(
                criterion_id="clarity",
                description="Professor evaluates organization and clarity.",
                weight=0.2,
                judge="professor",
            ),
        ]
    )
    answer = BlindAnswer(
        token="token-partial",
        question_no=1,
        answer_text="A relation contains tuples.",
        status="answered",
    )
    db_path = tmp_path / "assessment.sqlite3"

    result = assessor.assess_question(
        answer.token, question, answer, assessment_db_path=db_path
    )

    ask.assert_not_called()
    assert result.status == "draft"
    assert result.confirmed_points == pytest.approx(0.8)
    assert result.available_points == pytest.approx(0.8)
    assert result.open_criteria == ("clarity",)
    assert result.rule_check_score is None
    assert result.criteria[0].quote == "contains tuples"
    subjective = next(
        item for item in result.criteria if item.criterion_id == "clarity"
    )
    assert subjective.verdict is None
    assert subjective.quote is None
    assert subjective.status == "professor_to_judge"
    assert subjective.pass1 is None
    assert subjective.pass2 is None


def test_answered_question_with_only_not_met_verdicts_requires_review(
    tmp_path: Path, monkeypatch
) -> None:
    """An answered response with no confirmed criteria always requires review."""
    ask = Mock(side_effect=lambda *_args, **_kwargs: _judgment("not_met"))
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    question = _question(
        [
            Criterion(
                criterion_id="a",
                description="Does answer meet A?",
                weight=0.5,
                accepted_phrases=["a concept", "the A phrase"],
            ),
            Criterion(
                criterion_id="b",
                description="Does answer meet B?",
                weight=0.5,
                accepted_phrases=["b concept", "the B phrase"],
            ),
        ]
    )
    answer = BlindAnswer(
        token="token-suspicious-zero",
        question_no=1,
        answer_text="An unrelated but answered response.",
        status="answered",
    )

    result = assessor.assess_question(
        answer.token,
        question,
        answer,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert result.rule_check_score is None
    assert result.status == "professor_to_check"
    assert result.evidence.startswith(
        "no criteria confirmed on an answered question"
    )
    assert result.confirmed_points == 0
    assert result.open_criteria == ("a", "b")
    assert ask.call_count == 4


def test_model_judgment_converts_not_met_and_requires_met_quote() -> None:
    """The raw model schema accepts not_met but never returns it as an app verdict."""
    assert assessor.CriterionJudgment(verdict="not_met").quote is None
    with pytest.raises(ValidationError, match="requires a non-empty quote"):
        assessor.CriterionJudgment(verdict="met")
    with pytest.raises(ValidationError):
        assessor.CriterionJudgment.model_validate(
            {"verdict": "unclear", "quote": None}
        )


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


def test_pipeline_sources_never_read_expected_criteria() -> None:
    """Gold criterion labels are accessible only to the assessor grader."""
    source_paths = [
        * (ROOT / "src" / "submission_desk").glob("*.py"),
        ROOT / "scripts" / "run_pipeline.py",
    ]
    for source_path in source_paths:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        references = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "expected_criteria" in node.value
        ]
        assert references == [], source_path.name


def test_cached_criterion_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    """Identical answer content reuses its row without repeating model calls."""
    ask = Mock(
        side_effect=[
            _judgment("met", "This concept is organized as a single record."),
            _judgment("met", "This concept is organized as a single record."),
        ]
    )
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
    db_path = tmp_path / "assessment.sqlite3"
    criterion = _question().criteria[0]
    arguments = (
        "token-cache",
        1,
        criterion,
        "This concept is organized as a single record.",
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
        return _judgment("not_met")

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
    assert 0 < len(prompts) < 22
    assert len(prompts) % 2 == 0
    assert review_count >= 5


def test_pipeline_queues_all_no_evidence_review_reason(
    tmp_path: Path, monkeypatch
) -> None:
    """The coordinator queues question review when no criterion is confirmed."""
    ask = Mock(side_effect=lambda *_args, **_kwargs: _judgment("not_met"))
    monkeypatch.setattr(assessor.llm_client, "ask_structured", ask)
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
    shutil.copy2(
        SAMPLE_DIR / "submissions" / "01_regular_portal.meta.json",
        submissions_dir / "01_regular_portal.meta.json",
    )
    (submissions_dir / "01_regular_portal.txt").write_text(
        "Q1: unrelated answer with no key concepts\n"
        "Q2: unrelated answer with no key concepts\n"
        "Q3: unrelated answer with no key concepts\n"
        "Q4: unrelated answer with no key concepts\n",
        encoding="utf-8",
    )
    paths = {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }

    run_pipeline(sample_dir, assess_limit=1, **paths)

    with sqlite3.connect(paths["review_db_path"]) as connection:
        reasons = connection.execute(
            """
            SELECT reason FROM review_queue
            WHERE kind = 'assessment_check'
                AND reason LIKE 'no criteria confirmed on an answered question%'
            """
        ).fetchall()
    assert len(reasons) == 4
    assert ask.call_count > 0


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
        description="Does the answer state that a relation has attributes and tuples?",
        weight=1,
        accepted_phrases=["attributes and tuples", "rows described by attributes"],
    )
    not_met = Criterion(
        criterion_id="sample_absent_claim",
        description="Does the answer state that a tuple is a telephone number?",
        weight=1,
        accepted_phrases=[
            "tuple is a telephone number",
            "telephone-number tuple",
        ],
    )
    partial_answer = split_answer_text(
        (
            SAMPLE_DIR / "submissions" / "03_extension_portal.txt"
        ).read_text(encoding="utf-8")
    )[2]
    partial_criterion = rubric.questions[1].criteria[2]
    partial_result = assessor.assess_criterion(
        "integration-sample-partial",
        2,
        partial_criterion,
        partial_answer,
        question_text=rubric.questions[1].question_text,
        assessment_db_path=tmp_path / "assessment.sqlite3",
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
    print(f"sample hard partial verdict: {partial_result.verdict}")
    assert met_result.verdict == "met"
    assert not_met_result.verdict in {"no_evidence", "unclear"}
    assert partial_result.verdict in {"met", "no_evidence", "unclear"}
