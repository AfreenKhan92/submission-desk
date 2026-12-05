"""Shared question-heading pattern for rule checks and blind answer splitting."""

from __future__ import annotations

import re
import textwrap

HEADING_PATTERN = re.compile(
    r"^[\s#=\-*_]*"
    r"(?:Q(?:uestion)?\s*(?P<q_number>\d+)|(?P<d_number>\d+)\.(?!\d))"
    r"(?:\s*[:.)\-]\s*|\s+(?![=\-+*/%<>!&|])|(?=[\s#=\-*_]*$))"
    r"(?P<answer>.*?)"
    r"[\s#=\-*_]*$",
    re.IGNORECASE,
)


def split_answer_text(text: str) -> dict[int, str]:
    """Split answer text by detected question headings without adding content."""
    sections: dict[int, list[str]] = {}
    current_question: int | None = None
    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match is not None:
            question_number = match.group("q_number") or match.group("d_number")
            current_question = int(question_number)
            sections.setdefault(current_question, []).append(
                match.group("answer").strip()
            )
        elif current_question is not None:
            sections[current_question].append(line.rstrip())
    return {
        question_no: textwrap.dedent("\n".join(lines)).strip()
        for question_no, lines in sections.items()
    }
