"""Shared question-heading pattern for rule checks and blind answer splitting."""

from __future__ import annotations

import re

HEADING_PATTERN = re.compile(
    r"^[\s#=\-*_]*"
    r"(?:Q(?:uestion)?\s*(?P<q_number>\d+)|(?P<d_number>\d+)\.(?!\d))"
    r"(?:\s*[:.)\-]\s*|\s+(?![=\-+*/%<>!&|])|(?=[\s#=\-*_]*$))"
    r"(?P<answer>.*?)"
    r"[\s#=\-*_]*$",
    re.IGNORECASE,
)
