"""Tests for schema-constrained Ollama requests and their failure handling."""

import ast
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import httpx
import pytest
from pydantic import BaseModel

from submission_desk import llm_client


class Decision(BaseModel):
    """A small response schema used to exercise structured parsing."""

    answer: Literal["yes", "no", "unclear"]


def response_with(output: str) -> httpx.Response:
    """Build a successful Ollama envelope for a mocked HTTP call."""
    request = httpx.Request("POST", "http://localhost:11434/api/generate")
    return httpx.Response(200, json={"response": output}, request=request)


def test_valid_output_is_parsed_and_request_uses_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client sends JSON Schema and returns the validated Pydantic value."""
    post = Mock(return_value=response_with('{"answer":"yes"}'))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    monkeypatch.setenv("SD_MODEL", "test-model")

    result = llm_client.ask_structured(
        "Is the statement true?",
        Decision,
        system="Answer with a decision.",
    )

    assert result == Decision(answer="yes")
    args, kwargs = post.call_args
    assert args == ("http://localhost:11434/api/generate",)
    request = kwargs["json"]
    assert request["model"] == "test-model"
    assert request["format"] == Decision.model_json_schema()
    assert request["options"] == {"temperature": 0, "seed": 42}
    assert request["system"] == "Answer with a decision."
    assert isinstance(kwargs["timeout"], httpx.Timeout)
    assert kwargs["timeout"].connect == llm_client.CONNECT_TIMEOUT_SECONDS
    assert kwargs["timeout"].read == llm_client.REQUEST_TIMEOUT_SECONDS
    post.assert_called_once()


def test_default_model_is_used_when_environment_variable_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local runs use the documented small model unless SD_MODEL overrides it."""
    post = Mock(return_value=response_with('{"answer":"yes"}'))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    monkeypatch.delenv("SD_MODEL", raising=False)

    llm_client.ask_structured("Decide.", Decision)

    assert post.call_args.kwargs["json"]["model"] == "llama3.2:3b"


def test_invalid_output_is_retried_once_then_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One malformed response is retried and a valid second result is returned."""
    post = Mock(
        side_effect=[
            response_with('{"answer":"maybe"}'),
            response_with('{"answer":"unclear"}'),
        ]
    )
    monkeypatch.setattr(llm_client.httpx, "post", post)

    assert llm_client.ask_structured("Decide.", Decision) == Decision(
        answer="unclear"
    )
    assert post.call_count == 2


def test_invalid_output_twice_raises_llm_output_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client reports schema failures after exactly one retry."""
    post = Mock(return_value=response_with('{"answer":"maybe"}'))
    monkeypatch.setattr(llm_client.httpx, "post", post)

    with pytest.raises(llm_client.LLMOutputError, match="after 2 attempts"):
        llm_client.ask_structured("Decide.", Decision)

    assert post.call_count == 2


def test_unavailable_ollama_has_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connection failures explain that the local Ollama server must be started."""
    post = Mock(side_effect=httpx.ConnectError("connection refused"))
    monkeypatch.setattr(llm_client.httpx, "post", post)

    with pytest.raises(llm_client.OllamaUnavailableError, match="start the local"):
        llm_client.ask_structured("Decide.", Decision)


def test_client_does_not_import_identity_store() -> None:
    """The structured client has no direct dependency on identity persistence."""
    source_path = Path(llm_client.__file__)
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    imports.update(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )

    assert "submission_desk.identity_store" not in imports
    assert "identity_store" not in source


@pytest.mark.integration
def test_ollama_structured_response_when_local_server_is_available() -> None:
    """Exercise JSON-schema output against a reachable local Ollama service."""
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=2.0).raise_for_status()
    except httpx.HTTPError as error:
        pytest.skip(f"Local Ollama is not reachable: {error}")

    result = llm_client.ask_structured(
        "Is 2 + 2 equal to 4? Reply yes, no, or unclear.",
        Decision,
        system="Choose exactly one allowed answer.",
    )
    assert result.answer in {"yes", "no", "unclear"}
