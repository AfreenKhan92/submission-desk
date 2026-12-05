"""Anonymous, criterion-by-criterion draft assessment."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from submission_desk import assessment_store, blind_view, llm_client
from submission_desk.rubric import (
    AssessmentRubric,
    Criterion,
    DEFAULT_ASSIGNMENT_PATH,
    RubricQuestion,
    load_rubric,
    summarize_question,
)
from submission_desk.schemas import BlindAnswer

MAX_PROMPT_WORDS = 400
MAX_RETRIEVED_PARAGRAPHS = 3
ASSESSOR_SYSTEM_PROMPT = """Judge only whether the answer supports the one criterion.
Use met only when it is clearly satisfied; otherwise use not_met. For met, quote
exact evidence from the answer. The application converts not_met to no_evidence
for professor review. Never assign marks.

Fictional examples:
Question: What does a glim leaf do?
Criterion: Does it say the leaf stores dew in its center?
Accepted key phrases: stores dew; dew in its center
Answer: The glim leaf keeps dew in its center.
Output: {"verdict":"met","quote":"keeps dew in its center"}

Question: What helps a narl seed sprout?
Criterion: Does it say the seed needs moonlight to sprout?
Accepted key phrases: needs moonlight; moonlight to sprout
Answer: A narl seed sprouts after warm rain.
Output: {"verdict":"not_met","quote":null}"""

ACCEPTED_PHRASE_REASON = "accepted phrase found"
PHRASE_NEGATORS = {"not", "no", "never", "without"}
MAX_PHRASE_GAP = 2


class CriterionJudgment(BaseModel):
    """Strict model output; application verdicts never expose not_met."""

    model_config = ConfigDict(extra="forbid", strict=True)

    verdict: Literal["met", "not_met"]
    quote: str | None = None

    @model_validator(mode="after")
    def met_requires_quote(self) -> CriterionJudgment:
        if self.verdict == "met" and (
            self.quote is None or not self.quote.strip()
        ):
            raise ValueError("a met verdict requires a non-empty quote")
        return self


@dataclass(frozen=True)
class CriterionResult:
    """One validated, cached criterion verdict and its two model passes."""

    token: str
    question_no: int
    criterion_id: str
    judge: Literal["model", "professor"]
    verdict: Literal["met", "no_evidence", "unclear"] | None
    quote: str | None
    pass1: str | None
    pass2: str | None
    status: str
    reason: str | None
    answer_hash: str


@dataclass(frozen=True)
class QuestionAssessment:
    """Confirmed rubric weight, open criteria, or a deterministic rule result."""

    question_no: int
    status: Literal["draft", "professor_to_check", "rule_checked"]
    confirmed_points: float
    available_points: float
    open_criteria: tuple[str, ...]
    rule_check_score: float | None
    evidence: str
    criteria: tuple[CriterionResult, ...] = ()


def _normalized_quote(text: str) -> str:
    return " ".join(text.split()).casefold()


def _quote_is_found(quote: str, answer_text: str) -> bool:
    normalized_quote = _normalized_quote(quote)
    return bool(normalized_quote) and normalized_quote in _normalized_quote(answer_text)


def _stem_word(word: str) -> str:
    """Apply conservative plural and inflection reductions for phrase matching."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if len(word) > 5 and word.endswith("ing"):
        stem = word[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _stemmed_tokens(text: str) -> list[str]:
    return [
        _stem_word(word.casefold())
        for word in re.findall(r"\b\w+\b", text)
    ]


def _phrase_span(answer_text: str, accepted_phrase: str) -> tuple[int, int] | None:
    """Find a stemmed phrase's source span, allowing short parenthetical inserts."""
    token_matches = list(re.finditer(r"\b\w+\b", answer_text))
    answer_tokens = [_stem_word(match.group().casefold()) for match in token_matches]
    phrase_tokens = _stemmed_tokens(accepted_phrase)
    if not phrase_tokens:
        return None
    for start, token in enumerate(answer_tokens):
        if token != phrase_tokens[0]:
            continue
        position = start
        for phrase_token in phrase_tokens[1:]:
            next_position = next(
                (
                    candidate
                    for candidate in range(position + 1, position + MAX_PHRASE_GAP + 2)
                    if candidate < len(answer_tokens)
                    and answer_tokens[candidate] == phrase_token
                ),
                None,
            )
            if next_position is None:
                break
            position = next_position
        else:
            return token_matches[start].start(), token_matches[position].end()
    return None


def _phrase_match(
    answer_text: str, accepted_phrases: list[str]
) -> tuple[str, str] | None:
    """Return accepted wording and its exact answer span unless locally negated."""
    token_matches = list(re.finditer(r"\b\w+\b", answer_text))
    for phrase in accepted_phrases:
        span = _phrase_span(answer_text, phrase)
        if span is None:
            continue
        start = next(
            index
            for index, match in enumerate(token_matches)
            if match.start() == span[0]
        )
        end = next(
            index
            for index, match in enumerate(token_matches)
            if match.end() == span[1]
        )
        nearby_tokens = {
            match.group().casefold()
            for match in token_matches[max(0, start - 5) : end + 1]
        }
        if nearby_tokens & PHRASE_NEGATORS:
            continue
        return phrase, answer_text[span[0] : span[1]]
    return None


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
    return [paragraph for _, paragraph in ranked[:MAX_RETRIEVED_PARAGRAPHS]]


def _prompt(
    question_text: str,
    criterion_text: str,
    accepted_phrases: list[str],
    paragraphs: list[str],
) -> str:
    answer = "\n\n".join(paragraphs)
    phrase_hints = "; ".join(accepted_phrases)
    return (
        f"Question:\n{question_text}\n\n"
        f"Criterion:\n{criterion_text}\n"
        f"Accepted key phrases (hints, not required wording): {phrase_hints}\n\n"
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
    verdict: Literal["met", "no_evidence", "unclear"] | None,
    quote: str | None,
    pass1: str | None,
    pass2: str | None,
    reason: str | None,
    assessment_db_path: Path | None,
    *,
    status: str | None = None,
) -> CriterionResult:
    answer_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    stored_quote = quote if verdict == "met" else None
    result_status = status or (
        "professor_to_check"
        if verdict in {"no_evidence", "unclear"}
        or (verdict is None and criterion.judge == "model")
        else "professor_to_judge"
        if verdict is None
        else "assessed"
    )
    result = CriterionResult(
        token=token,
        question_no=question_no,
        criterion_id=criterion.criterion_id,
        judge=criterion.judge,
        verdict=verdict,
        quote=stored_quote,
        pass1=pass1,
        pass2=pass2,
        status=result_status,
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
        judge=criterion.judge,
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
    """Assess one model-judged criterion twice without identity metadata."""
    if criterion.judge != "model":
        raise ValueError("professor-judged criteria cannot be sent to the model")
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

    phrase_match = _phrase_match(answer_text, criterion.accepted_phrases)
    if phrase_match is not None:
        _, matched_text = phrase_match
        return _criterion_result(
            token,
            question_no,
            criterion,
            answer_text,
            "met",
            matched_text,
            None,
            None,
            ACCEPTED_PHRASE_REASON,
            assessment_db_path,
        )

    cached = _cached_result(
        token, question_no, criterion, answer_text, assessment_db_path
    )
    if (
        cached is not None
        and cached.reason not in {
            ACCEPTED_PHRASE_REASON,
            "no accepted key phrase found",
        }
        and cached.verdict in {"met", "no_evidence", "unclear"}
        and cached.pass1 != "not_met"
        and cached.pass2 != "not_met"
    ):
        return cached

    paragraphs = retrieve_paragraphs(answer_text, criterion.description)
    first, first_error = _request_pass(
        _prompt(
            question_text,
            criterion.description,
            criterion.accepted_phrases,
            paragraphs,
        )
    )
    if first is None:
        return _criterion_result(
            token,
            question_no,
            criterion,
            answer_text,
            "unclear",
            None,
            "invalid",
            None,
            f"pass 1 failed after retry: {first_error}",
            assessment_db_path,
        )

    first_verdict: Literal["met", "no_evidence", "invalid"]
    first_reason: str | None = None
    if first.verdict == "not_met":
        first_verdict = "no_evidence"
    elif first.quote is None or not _quote_is_found(first.quote, answer_text):
        first_verdict = "invalid"
        first_reason = "quote not found in answer"
    else:
        first_verdict = "met"

    reworded_criterion = (
        "Determine whether the answer demonstrates this requirement: "
        f"{criterion.description}"
    )
    second, second_error = _request_pass(
        _prompt(
            question_text,
            reworded_criterion,
            criterion.accepted_phrases,
            list(reversed(paragraphs)),
        )
    )
    if second is None:
        return _criterion_result(
            token,
            question_no,
            criterion,
            answer_text,
            "unclear",
            None,
            first_verdict,
            "invalid",
            first_reason or f"pass 2 failed after retry: {second_error}",
            assessment_db_path,
        )

    second_verdict: Literal["met", "no_evidence", "invalid"]
    second_reason: str | None = None
    if second.verdict == "not_met":
        second_verdict = "no_evidence"
    elif second.quote is None or not _quote_is_found(second.quote, answer_text):
        second_verdict = "invalid"
        second_reason = "quote not found in answer"
    else:
        second_verdict = "met"

    reasons = list(
        dict.fromkeys(reason for reason in (first_reason, second_reason) if reason)
    )
    if "invalid" in {first_verdict, second_verdict}:
        verdict: Literal["met", "no_evidence", "unclear"] = "unclear"
        if not reasons:
            reasons.append("invalid model output")
    elif first_verdict != second_verdict:
        verdict = "unclear"
        reasons.append("two-pass disagreement")
    elif first_verdict == "no_evidence":
        verdict = "no_evidence"
        reasons.append("model returned not_met; professor to check")
    else:
        verdict = "met"
    quote = (
        first.quote
        if verdict == "met"
        else second.quote
        if verdict == "met"
        else None
    )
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


def _non_model_result(
    token: str,
    question: RubricQuestion,
    criterion: Criterion,
    answer_text: str,
    assessment_db_path: Path | None,
    *,
    status: str,
    reason: str | None = None,
) -> CriterionResult:
    return _criterion_result(
        token,
        question.question_no,
        criterion,
        answer_text,
        None,
        None,
        None,
        None,
        reason,
        assessment_db_path,
        status=status,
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
        answer_text = answer.answer_text if answer is not None else ""
        reason = "question answer is unknown or unreadable"
        criteria = tuple(
            _non_model_result(
                token,
                question,
                criterion,
                answer_text,
                assessment_db_path,
                status=(
                    "professor_to_judge"
                    if criterion.judge == "professor"
                    else "professor_to_check"
                ),
                reason=reason,
            )
            for criterion in question.criteria
        )
        return QuestionAssessment(
            question_no=question.question_no,
            status="professor_to_check",
            confirmed_points=0,
            available_points=sum(
                c.weight for c in question.criteria if c.judge == "model"
            ),
            open_criteria=tuple(c.criterion_id for c in question.criteria),
            rule_check_score=None,
            evidence=reason,
            criteria=criteria,
        )
    if answer.status == "not_answered":
        return QuestionAssessment(
            question_no=question.question_no,
            status="rule_checked",
            confirmed_points=0,
            available_points=sum(
                c.weight for c in question.criteria if c.judge == "model"
            ),
            open_criteria=(),
            rule_check_score=0,
            evidence="question not answered (rule check)",
        )

    results: list[CriterionResult] = []
    for criterion in question.criteria:
        if criterion.judge == "professor":
            results.append(
                _non_model_result(
                    token,
                    question,
                    criterion,
                    answer.answer_text,
                    assessment_db_path,
                    status="professor_to_judge",
                )
            )
        else:
            results.append(
                assess_criterion(
                    token,
                    question.question_no,
                    criterion,
                    answer.answer_text,
                    question_text=question.question_text,
                    assessment_db_path=assessment_db_path,
                )
            )
    criteria = tuple(results)
    automatic = [result for result in criteria if result.judge == "model"]
    draft = summarize_question(question, criteria)
    all_unconfirmed = bool(automatic) and all(
        result.verdict == "no_evidence" for result in automatic
    )
    status: Literal["draft", "professor_to_check"] = (
        "professor_to_check"
        if all_unconfirmed
        or any(result.verdict == "unclear" for result in automatic)
        else "draft"
    )
    evidence_parts = [
        f"{result.criterion_id}={result.verdict}"
        + (f' "{result.quote}"' if result.quote else "")
        + (f" ({result.reason})" if result.reason else "")
        for result in automatic
    ]
    evidence_parts.extend(
        f"{result.criterion_id}=professor to judge"
        for result in criteria
        if result.judge == "professor"
    )
    if all_unconfirmed:
        evidence_parts.insert(0, "no criteria confirmed on an answered question")
    return QuestionAssessment(
        question_no=question.question_no,
        status=status,
        confirmed_points=draft.confirmed_points,
        available_points=draft.available_points,
        open_criteria=draft.open_criteria,
        rule_check_score=None,
        evidence="; ".join(evidence_parts),
        criteria=criteria,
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
