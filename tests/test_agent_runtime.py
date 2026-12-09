"""Three fake-client tests for run_llm_step failure handling."""

import sqlite3
from pathlib import Path

from pydantic import BaseModel

from submission_desk.agent_runtime import run_llm_step
from submission_desk.llm_client import LLMOutputError, OllamaUnavailableError


class FakeOutput(BaseModel):
    quote: str
    confidence: float


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "cache_db_path": tmp_path / "cache.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
    }


def test_broken_json_repaired_on_retry_and_cached(tmp_path: Path) -> None:
    """(a) Schema failure retries once, succeeds as repaired, and caches idempotently."""
    calls = 0

    def fake_ask(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMOutputError("invalid JSON")
        return FakeOutput(quote="exact quote", confidence=0.9)

    paths = _paths(tmp_path)
    first = run_llm_step(
        "triage",
        "prompt-a",
        FakeOutput,
        min_confidence=0.7,
        subject_id="sub-a",
        ask_fn=fake_ask,
        **paths,
    )
    second = run_llm_step(
        "triage",
        "prompt-a",
        FakeOutput,
        min_confidence=0.7,
        subject_id="sub-a",
        ask_fn=fake_ask,
        **paths,
    )

    assert first.status == "repaired"
    assert first.value == FakeOutput(quote="exact quote", confidence=0.9)
    assert second.cached is True
    assert second.value == first.value
    assert calls == 2


def test_fabricated_quote_rejected_twice_queues_once(tmp_path: Path) -> None:
    """(b) Validator failure retries once; repeated fabrication queues fabricated_output."""
    calls = 0

    def fake_ask(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
        nonlocal calls
        calls += 1
        return FakeOutput(quote="made up quote", confidence=0.95)

    def must_match(value: BaseModel) -> str | None:
        assert isinstance(value, FakeOutput)
        if value.quote != "real quote":
            return "quote not found verbatim"
        return None

    paths = _paths(tmp_path)
    first = run_llm_step(
        "triage",
        "prompt-b",
        FakeOutput,
        validators=[must_match],
        min_confidence=0.7,
        subject_id="sub-b",
        ask_fn=fake_ask,
        **paths,
    )
    second = run_llm_step(
        "triage",
        "prompt-b",
        FakeOutput,
        validators=[must_match],
        min_confidence=0.7,
        subject_id="sub-b",
        ask_fn=fake_ask,
        **paths,
    )

    assert first.status == "needs_human"
    assert first.value is None
    assert second.cached is True
    assert calls == 2
    with sqlite3.connect(paths["review_db_path"]) as conn:
        rows = conn.execute("SELECT item_id, kind FROM review_queue").fetchall()
    assert rows == [("sub-b:triage:fabricated_output", "fabricated_output")]


def test_low_confidence_queues_with_draft(tmp_path: Path) -> None:
    """(c) Low confidence routes to low_confidence queue with the draft preserved."""

    def fake_ask(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
        return FakeOutput(quote="real quote", confidence=0.4)

    paths = _paths(tmp_path)
    result = run_llm_step(
        "triage",
        "prompt-c",
        FakeOutput,
        min_confidence=0.7,
        subject_id="sub-c",
        ask_fn=fake_ask,
        **paths,
    )

    assert result.status == "needs_human"
    assert result.value == FakeOutput(quote="real quote", confidence=0.4)
    with sqlite3.connect(paths["review_db_path"]) as conn:
        rows = conn.execute("SELECT kind, reason FROM review_queue").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "low_confidence"
    assert "real quote" in rows[0][1]


def test_model_unavailable_is_queued_once_for_each_subject(tmp_path: Path) -> None:
    calls = 0

    def unavailable(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise OllamaUnavailableError("connection refused")

    paths = _paths(tmp_path)
    results = [
        run_llm_step(
            "triage",
            "same prompt",
            FakeOutput,
            subject_id=subject_id,
            ask_fn=unavailable,
            **paths,
        )
        for subject_id in ("sub-a", "sub-b")
    ]

    assert calls == 1
    assert all(result.status == "needs_human" for result in results)
    assert all(result.reason == "model unavailable" for result in results)
    with sqlite3.connect(paths["review_db_path"]) as connection:
        rows = connection.execute(
            "SELECT item_id, kind, reason FROM review_queue ORDER BY item_id"
        ).fetchall()
    assert rows == [
        ("sub-a:triage:model_failure", "model_failure", "model unavailable"),
        ("sub-b:triage:model_failure", "model_failure", "model unavailable"),
    ]
