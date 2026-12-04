"""Read-only assessment view that exposes only anonymous answer records."""

from __future__ import annotations

from pathlib import Path

from submission_desk.assessment_store import list_assessable as _list_assessable
from submission_desk.schemas import BlindAnswer


def list_assessable(
    assessment_db_path: Path | None = None,
) -> list[BlindAnswer]:
    """List unflagged blind answers without opening identity storage."""
    return _list_assessable(assessment_db_path)
