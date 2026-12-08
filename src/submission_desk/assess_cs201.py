"""Blind banded assessment for CS201 answers using rubric.csv (no identity access)."""

from __future__ import annotations

import csv
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field as PydanticField

from submission_desk import assessment_store, blind_view
from submission_desk.agent_runtime import AskFn, StepResult, run_llm_step
from submission_desk.code_checks import check_code_answer, q1_factual_errors, space_claim_mismatch
from submission_desk.schemas import BlindAnswer

BandName = Literal["Excellent", "Good", "Partial", "Poor", "unclear"]


class BandAssessmentOutput(BaseModel):
    """Structured rubric-band judgment returned by the model for one question."""

    band: BandName
    evidence_quote: str
    reason: str
    confidence: float = PydanticField(ge=0.0, le=1.0)


@dataclass(frozen=True)
class RubricBand:
    """One row from rubric.csv."""

    question_no: int
    max_marks: float
    band: str
    marks_range: str
    descriptor: str


@dataclass(frozen=True)
class QuestionBandDraft:
    """Blind draft result for one (token, question_no)."""

    token: str
    question_no: int
    band: str
    evidence_quote: str
    reason: str
    confidence: float
    status: Literal["draft", "professor_to_check", "rule_checked"]
    suggested_marks: float | None
    quote_ok: bool


def load_banded_rubric(rubric_csv_path: Path) -> dict[int, list[RubricBand]]:
    """Load CS201 banded descriptors from rubric.csv."""
    by_question: dict[int, list[RubricBand]] = {}
    with Path(rubric_csv_path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            q_no = int(row["question"].lstrip("Qq"))
            by_question.setdefault(q_no, []).append(
                RubricBand(
                    question_no=q_no,
                    max_marks=float(row["max_marks"]),
                    band=row["band"].strip(),
                    marks_range=row["marks_range"].strip(),
                    descriptor=row["descriptor"].strip(),
                )
            )
    return by_question


def _parse_midpoint(marks_range: str) -> float | None:
    if "-" not in marks_range or marks_range.startswith("-"):
        return None
    low_s, high_s = marks_range.split("-", 1)
    return (float(low_s) + float(high_s)) / 2.0


def _suggested_marks_for_band(
    question_no: int,
    band: str,
    rubric_rows: list[RubricBand],
) -> float | None:
    """Map non-low bands to deterministic rubric midpoints; never assign a low mark."""
    if band in {"Poor", "unclear"}:
        return None
    max_marks = rubric_rows[0].max_marks if rubric_rows else 0.0
    for row in rubric_rows:
        if row.band.casefold() == band.casefold():
            return _parse_midpoint(row.marks_range)
    # Q4 uses component rows (Time 0-8, Space 0-8, Use 0-4) totaling 20.
    fallback_ratios = {
        "Excellent": 0.90,
        "Good": 0.70,
        "Partial": 0.40,
    }
    ratio = fallback_ratios.get(band)
    return round(max_marks * ratio, 1) if ratio is not None else None


def _connect_drafts(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or assessment_store._configured_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS blind_band_drafts (
            token TEXT NOT NULL,
            question_no INTEGER NOT NULL,
            band TEXT NOT NULL,
            evidence_quote TEXT NOT NULL,
            reason TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            suggested_marks REAL,
            quote_ok INTEGER NOT NULL,
            PRIMARY KEY (token, question_no)
        )
        """
    )
    return connection


def save_band_draft(
    draft: QuestionBandDraft, assessment_db_path: Path | None = None
) -> None:
    """Persist one blind question draft keyed only by anonymous token."""
    with closing(_connect_drafts(assessment_db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO blind_band_drafts (
                token, question_no, band, evidence_quote, reason,
                confidence, status, suggested_marks, quote_ok
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(token, question_no) DO UPDATE SET
                band = excluded.band,
                evidence_quote = excluded.evidence_quote,
                reason = excluded.reason,
                confidence = excluded.confidence,
                status = excluded.status,
                suggested_marks = excluded.suggested_marks,
                quote_ok = excluded.quote_ok
            """,
            (
                draft.token,
                draft.question_no,
                draft.band,
                draft.evidence_quote,
                draft.reason,
                draft.confidence,
                draft.status,
                draft.suggested_marks,
                int(draft.quote_ok),
            ),
        )


def get_band_drafts(
    token: str, assessment_db_path: Path | None = None
) -> list[QuestionBandDraft]:
    """Read blind question drafts for one token."""
    with closing(_connect_drafts(assessment_db_path)) as connection:
        rows = connection.execute(
            """
            SELECT token, question_no, band, evidence_quote, reason,
                   confidence, status, suggested_marks, quote_ok
            FROM blind_band_drafts
            WHERE token = ?
            ORDER BY question_no
            """,
            (token,),
        ).fetchall()
    return [
        QuestionBandDraft(
            token=row[0],
            question_no=row[1],
            band=row[2],
            evidence_quote=row[3],
            reason=row[4],
            confidence=row[5],
            status=row[6],
            suggested_marks=row[7],
            quote_ok=bool(row[8]),
        )
        for row in rows
    ]


def _normalized_ws(text: str) -> str:
    return " ".join(text.split())


def assess_blind_answer(
    answer: BlindAnswer,
    rubric_rows: list[RubricBand],
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
    assessment_db_path: Path | None = None,
    related_code_answer: str | None = None,
) -> QuestionBandDraft:
    """Assess one blind answer using rubric wording or deterministic code checks."""
    if answer.status == "not_answered":
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band="not_answered",
            evidence_quote="",
            reason="question not answered (rule check)",
            confidence=1.0,
            status="rule_checked",
            suggested_marks=0.0,
            quote_ok=True,
        )
        save_band_draft(draft, assessment_db_path)
        return draft

    if answer.question_no in {2, 3}:
        code_result = check_code_answer(answer.answer_text, answer.question_no)
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band=code_result.suggested_band,
            evidence_quote="",
            reason=f"Code-check facts: {code_result.reason}",
            confidence=1.0 if code_result.all_tests_pass else 0.0,
            status=code_result.status,
            suggested_marks=(
                _suggested_marks_for_band(
                    answer.question_no, code_result.suggested_band, rubric_rows
                )
                if code_result.status == "draft"
                else None
            ),
            quote_ok=True,
        )
        save_band_draft(draft, assessment_db_path)
        return draft

    space_mismatch = (
        space_claim_mismatch(answer.answer_text, related_code_answer)
        if answer.question_no == 4 and related_code_answer is not None
        else None
    )

    if answer.status != "answered" or not answer.answer_text.strip():
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band="unclear",
            evidence_quote="",
            reason=f"answer status is {answer.status}; professor to check",
            confidence=0.0,
            status="professor_to_check",
            suggested_marks=None,
            quote_ok=False,
        )
        save_band_draft(draft, assessment_db_path)
        return draft

    rubric_text = "\n".join(
        f"- {row.band} ({row.marks_range}): {row.descriptor}"
        for row in rubric_rows
        if row.band != "Penalty"
    )
    prompt = (
        f"Assess Question Q{answer.question_no} using the rubric below.\n"
        "Choose band from: Excellent, Good, Partial, Poor, or unclear.\n"
        "Copy evidence_quote VERBATIM from the student's answer text (exact substring).\n"
        "If unsure, set band='unclear' and confidence < 0.6.\n\n"
        f"Rubric (Q{answer.question_no}, max {rubric_rows[0].max_marks:g} marks):\n"
        f"{rubric_text}\n\n"
        f"Student answer (Q{answer.question_no}):\n{answer.answer_text}"
    )

    norm_answer = _normalized_ws(answer.answer_text)

    def quote_in_answer(value: BaseModel) -> str | None:
        assert isinstance(value, BandAssessmentOutput)
        q = value.evidence_quote.strip()
        if not q:
            return "evidence_quote must not be empty"
        if q not in answer.answer_text and _normalized_ws(q) not in norm_answer:
            return "evidence_quote is not found verbatim in student answer"
        return None

    step: StepResult = run_llm_step(
        f"assess_q{answer.question_no}",
        prompt,
        BandAssessmentOutput,
        validators=[quote_in_answer],
        min_confidence=min_confidence,
        subject_id=f"{answer.token[:8]}:Q{answer.question_no}",
        system="Return valid JSON only. Never fabricate evidence quotes.",
        ask_fn=ask_fn,
        cache_db_path=cache_db_path,
        review_db_path=review_db_path,
        audit_db_path=audit_db_path,
    )

    if step.status == "needs_human" or not isinstance(step.value, BandAssessmentOutput):
        val = step.value if isinstance(step.value, BandAssessmentOutput) else None
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band=val.band if val else "unclear",
            evidence_quote=val.evidence_quote if val else "",
            reason=step.reason or (val.reason if val else "needs professor review"),
            confidence=val.confidence if val else 0.0,
            status="professor_to_check",
            suggested_marks=None,
            quote_ok=val is not None and quote_in_answer(val) is None,
        )
        if space_mismatch:
            draft = dataclass_replace(
                draft,
                reason=f"{draft.reason}; {space_mismatch}",
            )
        save_band_draft(draft, assessment_db_path)
        return draft

    out = step.value
    quote_ok = quote_in_answer(out) is None
    factual_errors = (
        q1_factual_errors(answer.answer_text) if answer.question_no == 1 else ()
    )
    band = out.band
    reason = out.reason
    if factual_errors and band in {"Excellent", "Good"}:
        band = "Partial"
        reason = f"{reason}; deterministic factual checks: {', '.join(factual_errors)}"
    if out.band in {"Poor", "unclear"}:
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band=band,
            evidence_quote=out.evidence_quote,
            reason=f"{reason} (escalated: never assign automatic low mark)",
            confidence=out.confidence,
            status="professor_to_check",
            suggested_marks=None,
            quote_ok=quote_ok,
        )
    else:
        draft = QuestionBandDraft(
            token=answer.token,
            question_no=answer.question_no,
            band=band,
            evidence_quote=out.evidence_quote,
            reason=reason,
            confidence=out.confidence if not space_mismatch else 0.0,
            status="draft",
            suggested_marks=_suggested_marks_for_band(answer.question_no, band, rubric_rows),
            quote_ok=quote_ok,
        )
    if space_mismatch:
        draft = dataclass_replace(
            draft,
            reason=f"{draft.reason}; {space_mismatch}",
            confidence=0.0,
            status="professor_to_check",
            suggested_marks=None,
        )
    save_band_draft(draft, assessment_db_path)
    return draft


def assess_blind_token(
    token: str,
    rubric: dict[int, list[RubricBand]],
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
    assessment_db_path: Path | None = None,
) -> list[QuestionBandDraft]:
    """Assess all assessable answers for one anonymous token via blind_view."""
    answers = {
        ans.question_no: ans
        for ans in blind_view.list_assessable(assessment_db_path)
        if ans.token == token
    }
    drafts: list[QuestionBandDraft] = []
    for question_no in sorted(rubric):
        ans = answers.get(question_no)
        if ans is None:
            continue
        drafts.append(
            assess_blind_answer(
                ans,
                rubric[question_no],
                min_confidence=min_confidence,
                ask_fn=ask_fn,
                cache_db_path=cache_db_path,
                review_db_path=review_db_path,
                audit_db_path=audit_db_path,
                assessment_db_path=assessment_db_path,
                related_code_answer=(
                    answers[3].answer_text
                    if question_no == 4 and 3 in answers
                    else ("" if question_no == 4 else None)
                ),
            )
        )
    return drafts


def compute_final_draft_marks(
    drafts: list[QuestionBandDraft],
    *,
    late_penalty_pct: int | None = 0,
    q1_over_200_words: bool = False,
) -> tuple[float | None, float | None, float | None]:
    """Apply deterministic Q1 -3 and late_penalty_pct outside the model.

    Returns (raw_subtotal, q1_penalty, final_marks) or (None, ...) if any question
    is unresolved (`professor_to_check`).
    """
    q1_penalty = 3.0 if q1_over_200_words else 0.0
    if any(d.suggested_marks is None for d in drafts):
        known = sum(d.suggested_marks for d in drafts if d.suggested_marks is not None)
        return round(max(0.0, known - q1_penalty), 2), q1_penalty, None
    raw_subtotal = sum(d.suggested_marks or 0.0 for d in drafts)
    after_q1 = max(0.0, raw_subtotal - q1_penalty)
    if late_penalty_pct is None:
        return round(after_q1, 2), q1_penalty, None
    final_marks = round(max(0.0, after_q1 * (1.0 - late_penalty_pct / 100.0)), 2)
    return round(raw_subtotal, 2), q1_penalty, final_marks
