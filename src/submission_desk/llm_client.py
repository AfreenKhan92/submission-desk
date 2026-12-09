"""Small Ollama client for schema-validated structured responses."""

from __future__ import annotations

import os

import httpx
from pydantic import BaseModel, ValidationError

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
REQUEST_TIMEOUT_SECONDS = 120.0
CONNECT_TIMEOUT_SECONDS = 3.0
RETRY_COUNT = 1


class LLMOutputError(RuntimeError):
    """Raised when Ollama fails to return schema-valid output after retrying."""


class OllamaUnavailableError(RuntimeError):
    """Raised when no local Ollama service accepts the request."""


class _InvalidOllamaResponse(ValueError):
    """Internal marker for malformed Ollama response envelopes."""


def _request_output(prompt: str, schema: type[BaseModel], system: str | None) -> str:
    """Request one response using Ollama's native structured-output format."""
    request: dict[str, object] = {
        "model": os.getenv("SD_MODEL", DEFAULT_MODEL),
        "prompt": prompt,
        "format": schema.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0, "seed": 42},
    }
    if system is not None:
        request["system"] = system

    try:
        response = httpx.post(
            OLLAMA_GENERATE_URL,
            json=request,
            timeout=httpx.Timeout(
                REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS
            ),
        )
    except httpx.ConnectError as error:
        raise OllamaUnavailableError(
            "Cannot connect to Ollama at http://localhost:11434; "
            "start the local Ollama server and try again."
        ) from error
    except httpx.TimeoutException as error:
        raise OllamaUnavailableError(
            "The Ollama request timed out after 120 seconds; "
            "check that the local server and model are available."
        ) from error

    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as error:
        raise _InvalidOllamaResponse("Ollama returned invalid JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("response"), str):
        raise _InvalidOllamaResponse("Ollama response is missing its text output")
    return payload["response"]


def ask_structured(
    prompt: str,
    schema: type[BaseModel],
    system: str | None = None,
) -> BaseModel:
    """Return a validated model using only caller-supplied strings and schema."""
    last_error: ValidationError | _InvalidOllamaResponse | None = None
    for _ in range(RETRY_COUNT + 1):
        try:
            output = _request_output(prompt, schema, system)
            return schema.model_validate_json(output)
        except (ValidationError, _InvalidOllamaResponse) as error:
            last_error = error

    raise LLMOutputError(
        f"Ollama returned output that did not match {schema.__name__} "
        f"after {RETRY_COUNT + 1} attempts."
    ) from last_error
