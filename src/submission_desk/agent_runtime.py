"""Bounded LLM execution wrapper with repair retry, validation, audit, and caching."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ValidationError

from submission_desk import audit_log, llm_client, review_queue

DEFAULT_CACHE_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "llm_cache.sqlite3"
)

StepStatus = Literal["ok", "repaired", "needs_human"]
ValidatorFn = Callable[[BaseModel], str | None]
AskFn = Callable[..., BaseModel]


@dataclass(frozen=True)
class StepResult:
    """Result of one bounded structured LLM call."""

    status: StepStatus
    value: Any | None
    reason: str | None = None
    trace: tuple[str, ...] = field(default_factory=tuple)
    cached: bool = False


def _connect_cache(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DEFAULT_CACHE_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_step_cache (
            cache_key TEXT PRIMARY KEY,
            agent TEXT NOT NULL,
            status TEXT NOT NULL,
            value_json TEXT,
            reason TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    return connection


def _cache_key(agent: str, prompt: str) -> str:
    return hashlib.sha256(f"{agent}\n{prompt}".encode("utf-8")).hexdigest()


def _load_cached(
    key: str,
    schema: type[BaseModel],
    cache_db_path: Path | None,
) -> StepResult | None:
    with closing(_connect_cache(cache_db_path)) as connection:
        row = connection.execute(
            "SELECT status, value_json, reason FROM llm_step_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if row is None:
        return None
    status, value_json, reason = row
    value = schema.model_validate_json(value_json) if value_json is not None else None
    return StepResult(status=status, value=value, reason=reason, cached=True)


def _save_cached(
    key: str,
    agent: str,
    result: StepResult,
    cache_db_path: Path | None,
) -> None:
    value_json = (
        result.value.model_dump_json()
        if isinstance(result.value, BaseModel)
        else None
    )
    with closing(_connect_cache(cache_db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO llm_step_cache (
                cache_key, agent, status, value_json, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO NOTHING
            """,
            (
                key,
                agent,
                result.status,
                value_json,
                result.reason,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def _run_validators(
    value: BaseModel, validators: Sequence[ValidatorFn]
) -> str | None:
    for validator in validators:
        try:
            error = validator(value)
        except ValueError as exc:
            return str(exc)
        if error:
            return error
    return None


def _record_attempt(
    *,
    agent: str,
    subject_id: str,
    attempt: int,
    outcome: str,
    detail: str,
    trace_lines: list[str],
    audit_db_path: Path | None,
) -> None:
    safe_detail = " ".join(detail.split())
    trace_lines.append(
        f"{subject_id} | {agent} | attempt={attempt} | outcome={outcome} | {safe_detail}"
    )
    audit_log.log_transition(
        submission_id=subject_id,
        actor=agent,
        from_state=f"attempt_{attempt}",
        to_state=outcome,
        reason=safe_detail,
        db_path=audit_db_path,
    )


def run_llm_step(
    agent: str,
    prompt: str,
    schema: type[BaseModel],
    validators: Sequence[ValidatorFn] = (),
    min_confidence: float = 0.0,
    subject_id: str = "unknown",
    *,
    system: str | None = None,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
) -> StepResult:
    """Run one bounded structured LLM step with schema/validator retries and caching."""
    key = _cache_key(agent, prompt)
    cached = _load_cached(key, schema, cache_db_path)
    if cached is not None:
        if cached.reason == "model unavailable" and cached.status == "needs_human":
            review_queue.add_item(
                f"{subject_id}:{agent}:model_failure",
                "model_failure",
                "model unavailable",
                review_db_path,
            )
        return cached

    caller = ask_fn or llm_client.ask_structured
    trace_lines: list[str] = []
    current_prompt = prompt
    repaired = False
    schema_retried = False
    validator_retried = False
    attempt = 0

    while True:
        attempt += 1
        try:
            raw_result = caller(current_prompt, schema, system=system)
            value = (
                raw_result
                if isinstance(raw_result, schema)
                else schema.model_validate(raw_result)
            )
        except llm_client.OllamaUnavailableError:
            reason = "model unavailable"
            _record_attempt(
                agent=agent,
                subject_id=subject_id,
                attempt=attempt,
                outcome="model_unavailable",
                detail=reason,
                trace_lines=trace_lines,
                audit_db_path=audit_db_path,
            )
            review_queue.add_item(
                f"{subject_id}:{agent}:model_failure",
                "model_failure",
                reason,
                review_db_path,
            )
            result = StepResult(
                status="needs_human",
                value=None,
                reason=reason,
                trace=tuple(trace_lines),
            )
            _save_cached(key, agent, result, cache_db_path)
            return result
        except (
            llm_client.LLMOutputError,
            ValidationError,
            ValueError,
        ) as error:
            reason = f"{type(error).__name__}: {error}"
            _record_attempt(
                agent=agent,
                subject_id=subject_id,
                attempt=attempt,
                outcome="schema_error",
                detail=reason,
                trace_lines=trace_lines,
                audit_db_path=audit_db_path,
            )
            if not schema_retried:
                schema_retried = True
                repaired = True
                current_prompt = (
                    f"{prompt}\n\nPrevious output failed schema validation: {error}. "
                    "Return valid JSON matching the requested schema."
                )
                continue
            review_queue.add_item(
                f"{subject_id}:{agent}:model_failure",
                "model_failure",
                reason,
                review_db_path,
            )
            result = StepResult(
                status="needs_human",
                value=None,
                reason=reason,
                trace=tuple(trace_lines),
            )
            _save_cached(key, agent, result, cache_db_path)
            return result

        validation_error = _run_validators(value, validators)
        if validation_error is not None:
            _record_attempt(
                agent=agent,
                subject_id=subject_id,
                attempt=attempt,
                outcome="validator_error",
                detail=validation_error,
                trace_lines=trace_lines,
                audit_db_path=audit_db_path,
            )
            if not validator_retried:
                validator_retried = True
                repaired = True
                current_prompt = (
                    f"{prompt}\n\nValidation error: {validation_error}. "
                    "Fix this error using only exact verbatim evidence."
                )
                continue
            review_queue.add_item(
                f"{subject_id}:{agent}:fabricated_output",
                "fabricated_output",
                validation_error,
                review_db_path,
            )
            result = StepResult(
                status="needs_human",
                value=None,
                reason=validation_error,
                trace=tuple(trace_lines),
            )
            _save_cached(key, agent, result, cache_db_path)
            return result

        confidence = getattr(value, "confidence", None)
        if isinstance(confidence, (int, float)) and confidence < min_confidence:
            reason = (
                f"confidence {confidence:.2f} < min_confidence {min_confidence:.2f}"
            )
            _record_attempt(
                agent=agent,
                subject_id=subject_id,
                attempt=attempt,
                outcome="low_confidence",
                detail=reason,
                trace_lines=trace_lines,
                audit_db_path=audit_db_path,
            )
            review_queue.add_item(
                f"{subject_id}:{agent}:low_confidence",
                "low_confidence",
                f"{reason}; draft={value.model_dump_json()}",
                review_db_path,
            )
            result = StepResult(
                status="needs_human",
                value=value,
                reason=reason,
                trace=tuple(trace_lines),
            )
            _save_cached(key, agent, result, cache_db_path)
            return result

        status: StepStatus = "repaired" if repaired else "ok"
        _record_attempt(
            agent=agent,
            subject_id=subject_id,
            attempt=attempt,
            outcome=status,
            detail="validated",
            trace_lines=trace_lines,
            audit_db_path=audit_db_path,
        )
        result = StepResult(
            status=status,
            value=value,
            reason=None,
            trace=tuple(trace_lines),
        )
        _save_cached(key, agent, result, cache_db_path)
        return result
