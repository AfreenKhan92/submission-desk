"""Tests for schema guarantees that prevent unsupported facts."""

import pytest
from pydantic import ValidationError

from submission_desk.schemas import Field


def test_known_field_requires_non_empty_evidence() -> None:
    """Known extracted facts must be traceable to their source material."""
    with pytest.raises(ValidationError):
        Field[str](value="known")

    with pytest.raises(ValidationError):
        Field[str](value="known", evidence="   ")


def test_unknown_field_can_have_no_evidence() -> None:
    """Unknown values stay explicitly unknown instead of being guessed."""
    fact = Field[str](value=None)

    assert fact.value is None
    assert fact.evidence is None
