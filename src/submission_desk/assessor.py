"""Anonymous, criterion-by-criterion draft assessment."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from submission_desk import assessment_store, blind_view, llm_client
from submission_desk.rubric import (
    AssessmentRubric,
    Criterion,
    DEFAULT_ASSIGNMENT_PATH,
    RubricQuestion,
    load_rubric,
    score_question,
)
from submission_desk.schemas import BlindAnswer

MAX_PROMPT_WORDS = 400
MAX_RETRIEVED_PARAGRAPHS = 3
ASSESSOR_SYSTEM_PROMPT = (
    "Judge only whether the answer supports the single criterion. Use met "
    "when the criterion is clearly satisfied, not_met when it is clearly "
    "not satisfied, and unclear when the evidence is insufficient or mixed. "
    "For met, quote exact evidence from the answer. Never assign marks."
)


class CriterionJudgment(BaseModel):
    """Strict model output; marks are deliberately absent."""

    model_config = ConfigDict(extra="forbid", strict=True)

    verdict: Literal["met", "not_met", "unclear"]
    quote: str


@dataclass(frozen=True)
class CriterionResult:
    """One validated, cached criterion verdict and its two model passes."""

    token: str
    question_no: int
    criterion_id: str
    verdict: Literal["met", "not_met", "unclear"]
    quote: str
    pass1: str | None
    pass2: str | None
    status: str
    reason: str | None
    answer_hash: str


@dataclass(frozen=True)
class QuestionAssessment:
    """A draft question score or an explicit professor-review flag."""

    question_no: int
    score: float | None
    status: Literal["scored", "professor_to_check"]
    evidence: str
    criteria: tuple[CriterionResult, ...] = ()


def _normalized_quote(text: str) -> str:
    return " ".join(text.split()).casefold()


def _quote_is_found(quote: str, answer_text: str) -> bool:
    normalized_quote = _normalized_quote(quote)
    return bool(normalized_quote) and normalized_quote in _normalized_quote(answer_text)


def retrieve_paragraphs(
    answer_text: str,
    criterion_description: str,
    *,
    max_words: int = MAX_PROMPT_WORDS,
) -> list[str]:
    """Return all short answers or the three paragraphs with greatest word overlap."""
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", answer_text.strip())
        if paragraph.strip()
    ]
    if len(answer_text.split()) <= max_words:
        return paragraphs

    criterion_words = {
        word.casefold()
        for word in re.findall(r"\b\w+\b", criterion_description)
    }
    ranked = sorted(
        enumerate(paragraphs),
        key=lambda item: (
            -sum(
                word.casefold() in criterion_words
                for word in re.findall(r"\b\w+\b", item[1])
            ),
            item[0],
        ),
    )
    return [
        paragraph
        for _, paragraph in ranked[:MAX_RETRIEVED_PARAGRAPHS]
    ]


def _prompt(
    question_text: str,
    criterion_text: str,
    paragraphs: list[str],
) -> str:
    answer = "\n\n".join(paragraphs)
    return (
        f"Question:\n{question_text}\n\n"
        f"Criterion:\n{criterion_text}\n\n"
        f"Answer:\n{answer}"
    )


def _request_pass(
    prompt: str,
) -> tuple[CriterionJudgment | None, str | None]:
    try:
        output = llm_client.ask_structured(
            prompt,
            CriterionJudgment,
            system=ASSESSOR_SYSTEM_PROMPT,
        )
    except (llm_client.LLMOutputError, llm_client.OllamaUnavailableError) as error:
        return None, f"{type(error).__name__}: {error}"
    try:
        return CriterionJudgment.model_validate(output.model_dump()), None
    except (AttributeError, ValidationError) as error:
        return None, f"invalid structured output: {error}"


def _criterion_result(
    token: str,
    question_no: int,
    criterion: Criterion,
    answer_text: str,
    verdict: Literal["met", "not_met", "unclear"],
    quote: str,
    pass1: str | None,
    pass2: str | None,
    reason: str | None,
    assessment_db_path: Path | None,
) -> CriterionResult:
    answer_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    result = CriterionResult(
        token=token,
        question_no=question_no,
        criterion_id=criterion.criterion_id,
        verdict=verdict,
        quote=quote,
        pass1=pass1,
        pass2=pass2,
        status="professor_to_check" if verdict == "unclear" else "assessed",
        reason=reason,
        answer_hash=answer_hash,
    )
    assessment_store.save_assessment_result(
        assessment_store.AssessmentCriterionRecord(
            token=result.token,
            question_no=result.question_no,
            criterion_id=result.criterion_id,
            verdict=result.verdict,
            quote=result.quote,
            pass1=result.pass1,
            pass2=result.pass2,
            status=result.status,
            reason=result.reason,
            answer_hash=result.answer_hash,
        ),
        assessment_db_path,
    )
    return result


def _cached_result(
    token: str,
    question_no: int,
    criterion: Criterion,
    answer_text: str,
    assessment_db_path: Path | None,
) -> CriterionResult | None:
    answer_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    cached = assessment_store.get_assessment_result(
        token,
        question_no,
        criterion.criterion_id,
        answer_hash,
        assessment_db_path,
    )
    if cached is None:
        return None
    return CriterionResult(
        token=cached.token,
        question_no=cached.question_no,
        criterion_id=cached.criterion_id,
        verdict=cached.verdict,
        quote=cached.quote,
        pass1=cached.pass1,
        pass2=cached.pass2,
        status=cached.status,
        reason=cached.reason,
        answer_hash=cached.answer_hash,
    )


def assess_criterion(
    token: str,
    question_no: int,
    criterion: Criterion,
    answer_text: str,
    *,
    question_text: str | None = None,
    assessment_db_path: Path | None = None,
) -> CriterionResult:
    """Assess one criterion twice without exposing submission identity metadata."""
    if question_text is None:
        question_text = next(
            (
                question.question_text
                for question in load_rubric(DEFAULT_ASSIGNMENT_PATH).questions
                if question.question_no == question_no
            ),
            None,
        )
        if question_text is None:
            raise ValueError(f"question {question_no} is missing from the rubric")
    cached = _cached_result(
        token, question_no, criterion, answer_text, assessment_db_path
    )
    if cached is not None:
        return cached

    answer_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    paragraphs = retrieve_paragraphs(answer_text, criterion.description)
    first, first_error = _request_pass(
        _prompt(question_text, criterion.description, paragraphs)
    )
    if first is None:
        return _criterion_result(
            token,
            question_no,
            criterion,
            answer_text,
            "unclear",
            "",
            None,
            None,
            f"pass 1 failed after retry: {first_error}",
            assessment_db_path,
        )

    first_verdict = first.verdict
    first_reason: str | None = None
    if first.verdict == "met" and not _quote_is_found(first.quote, answer_text):
        first_verdict = "unclear"
        first_reason = "quote not found in answer"

    reworded_criterion = (
        "Determine whether the answer demonstrates this requirement: "
        f"{criterion.description}"
    )
    second_paragraphs = list(reversed(paragraphs))
    second, second_error = _request_pass(
        _prompt(question_text, reworded_criterion, second_paragraphs)
    )
    if second is None:
        return _criterion_result(
            token,
            question_no,
            criterion,
            answer_text,
            "unclear",
            first.quote if first_reason is None else "",
            first_verdict,
            None,
            first_reason or f"pass 2 failed after retry: {second_error}",
            assessment_db_path,
        )

    second_verdict = second.verdict
    second_reason: str | None = None
    if second.verdict == "met" and not _quote_is_found(second.quote, answer_text):
        second_verdict = "unclear"
        second_reason = "quote not found in answer"

    reasons = list(
        dict.fromkeys(reason for reason in (first_reason, second_reason) if reason)
    )
    if first_verdict == "unclear" or second_verdict == "unclear":
        verdict: Literal["met", "not_met", "unclear"] = "unclear"
        if not reasons:
            reasons.append("one or both passes were unclear")
    elif first_verdict != second_verdict:
        verdict = "unclear"
        reasons.append("two-pass disagreement")
    else:
        verdict = first_verdict
    quote = ""
    if first_reason is None and _quote_is_found(first.quote, answer_text):
        quote = first.quote
    elif second_reason is None and _quote_is_found(second.quote, answer_text):
        quote = second.quote
    return _criterion_result(
        token,
        question_no,
        criterion,
        answer_text,
        verdict,
        quote,
        first_verdict,
        second_verdict,
        "; ".join(reasons) or None,
        assessment_db_path,
    )


def assess_question(
    token: str,
    question: RubricQuestion,
    answer: BlindAnswer | None,
    *,
    assessment_db_path: Path | None = None,
) -> QuestionAssessment:
    """Assess one blind answer or return a deterministic review-gated result."""
    if answer is None or answer.status in {"unknown", "unreadable"}:
        return QuestionAssessment(
            question_no=question.question_no,
            score=None,
            status="professor_to_check",
            evidence="question answer is unknown or unreadable",
        )
    if answer.status == "not_answered":
        return QuestionAssessment(
            question_no=question.question_no,
            score=0,
            status="scored",
            evidence="question not answered (rule check)",
        )

    results = tuple(
        assess_criterion(
            token,
            question.question_no,
            criterion,
            answer.answer_text,
            question_text=question.question_text,
            assessment_db_path=assessment_db_path,
        )
        for criterion in question.criteria
    )
    score = score_question(question, results)
    if score is None:
        evidence = "; ".join(
            f"{result.criterion_id}: {result.reason or 'unclear'}"
            for result in results
            if result.verdict == "unclear"
        )
        return QuestionAssessment(
            question_no=question.question_no,
            score=None,
            status="professor_to_check",
            evidence=evidence,
            criteria=results,
        )
    evidence = "; ".join(
        f"{result.criterion_id}={result.verdict}"
        + (f' "{result.quote}"' if result.quote else "")
        for result in results
    )
    return QuestionAssessment(
        question_no=question.question_no,
        score=score,
        status="scored",
        evidence=evidence,
        criteria=results,
    )


def assess_token(
    token: str,
    rubric: AssessmentRubric,
    *,
    assessment_db_path: Path | None = None,
) -> list[QuestionAssessment]:
    """Assess all rubric questions by retrieving answers only from blind_view."""
    answers = {
        answer.question_no: answer
        for answer in blind_view.list_assessable(assessment_db_path)
        if answer.token == token
    }
    return [
        assess_question(
            token,
            question,
            answers.get(question.question_no),
            assessment_db_path=assessment_db_path,
        )
        for question in rubric.questions
    ]
