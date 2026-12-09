"""Anonymous, deterministic feedback drafts and counted class summaries."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from submission_desk.assess_cs201 import QuestionBandDraft


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or (
        Path(__file__).resolve().parents[2] / "data" / "assessment.sqlite3"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_drafts (
            token TEXT PRIMARY KEY,
            lines_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_class_summary (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            lines_json TEXT NOT NULL
        )
        """
    )
    return connection


CHECK_NAME_LABELS: dict[str, str] = {
    "wrong_nesting": "nested brackets",
    "wrong_closer": "closers that do not match their opener",
    "timeout": "did not finish in time",
    "empty": "empty input",
    "single": "single-node list",
    "three": "three-node list",
    "all_types": "all bracket types",
    "nested": "valid nested brackets",
    "empty_closer": "a closing bracket on an empty stack",
    "unclosed": "unclosed opening brackets",
    "text_around": "brackets with surrounding text",
    "function_not_defined": "missing function definition",
    "execution": "code execution",
    "worker_start": "check runner startup",
    "sandbox_setup": "check runner setup",
    "worker_output": "check runner output",
}
RAW_CHECK_NAMES: tuple[str, ...] = tuple(
    name for name in CHECK_NAME_LABELS if "_" in name or name == "timeout"
)
BANNED_FEEDBACK_WORDS: tuple[str, ...] = (
    "quote",
    "supporting",
    "evidence",
    "model",
    "confidence",
    "band",
    "method",
)


def find_banned_feedback_words(text: str) -> tuple[str, ...]:
    """Return any banned internal/rubric terms present as words in student text."""
    return tuple(
        word
        for word in BANNED_FEEDBACK_WORDS
        if re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE)
    )


def translate_check_name(case_name: str) -> str:
    """Convert an internal code-check identifier into plain English."""
    return CHECK_NAME_LABELS.get(case_name, case_name.replace("_", " "))


def _format_failed_cases(failed_cases: Sequence[object]) -> str:
    translated = list(
        dict.fromkeys(translate_check_name(str(case)) for case in failed_cases)
    )
    if not translated:
        return ""
    if len(translated) == 1:
        return translated[0]
    if len(translated) == 2:
        return f"{translated[0]} or {translated[1]}"
    return f"{', '.join(translated[:-1])} or {translated[-1]}"


def _code_facts(draft: QuestionBandDraft) -> dict | None:
    prefix = "Code-check facts: "
    if not draft.reason.startswith(prefix):
        return None
    try:
        value = json.loads(draft.reason[len(prefix) :])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def build_feedback_lines(
    drafts: Sequence[QuestionBandDraft],
    *,
    q1_over_200_words: bool = False,
) -> tuple[str, ...]:
    """Create two or three short feedback lines from deterministic facts only."""
    lines: list[str] = []
    for draft in sorted(drafts, key=lambda item: item.question_no):
        facts = _code_facts(draft)
        if facts is not None and draft.question_no == 2:
            if facts.get("all_tests_pass") and facts.get("in_place"):
                lines.append(
                    "Q2: Your reverse function handled empty, single and longer "
                    "lists and reused the original nodes. Nicely done."
                )
            elif facts.get("in_place") is False:
                lines.append(
                    "Q2: Your function returned the expected values for the "
                    "three-node check, but created replacement nodes; rewire the "
                    "original nodes to meet the in-place requirement."
                )
            elif facts.get("timed_out") or "timeout" in (
                facts.get("failed_cases") or ()
            ):
                lines.append(
                    "Q2: Your reverse function did not finish in time; make sure "
                    "each loop iteration advances to the next node."
                )
            elif facts.get("defined") is False:
                lines.append(
                    "Q2: The checks could not find a reverse_list function; define "
                    "that function so its behavior can be tested."
                )
            elif facts.get("failed_cases"):
                cases = _format_failed_cases(facts["failed_cases"])
                lines.append(
                    f"Q2: Your reverse function did not pass the {cases} check(s); "
                    "trace the pointer updates and verify the returned order."
                )
            else:
                lines.append(
                    "Q2: The reverse-list checks need professor review before "
                    "feedback can be finalized."
                )
        elif facts is not None and draft.question_no == 3:
            if facts.get("all_tests_pass") and facts.get("uses_stack"):
                lines.append(
                    "Q3: Your checker passed the balanced, unbalanced and nested "
                    "bracket cases using a stack. Nicely done."
                )
            elif facts.get("uses_stack") is False:
                if facts.get("all_tests_pass"):
                    lines.append(
                        "Q3: Your checker passed the tested bracket cases, but no "
                        "stack was detected; try pushing openers and popping on "
                        "closers, as the question asks."
                    )
                else:
                    lines.append(
                        "Q3: The checks did not detect a stack in your checker, as "
                        "the question asks; try pushing openers and popping on closers."
                    )
            elif facts.get("failed_cases"):
                cases = _format_failed_cases(facts["failed_cases"])
                lines.append(
                    f"Q3: Your checker used a stack but did not pass the cases with {cases}; "
                    "compare each closer with the opener at the top."
                )
            else:
                lines.append(
                    f"Q{draft.question_no}: The code checks need professor review "
                    "before feedback can be finalized."
                )
        elif draft.question_no == 1 and draft.reason.startswith(
            "Deterministic factual checks: "
        ):
            findings = {
                "linked-list index access claimed O(1)": (
                    "Your answer states linked-list index access is O(1); "
                    "reaching an index requires traversal, so revise that "
                    "complexity claim."
                ),
                "array front insertion claimed O(1) without a shift": (
                    "Your answer claims array front insertion is O(1); later "
                    "items must shift, so revise the complexity to account for "
                    "that work."
                ),
                "linked lists claimed to use less memory": (
                    "Your answer says linked lists use less memory, but each node "
                    "also stores a link; account for that overhead in the "
                    "comparison."
                ),
            }
            details = [
                findings.get(finding, "Review this checked complexity claim.")
                for finding in draft.reason.removeprefix(
                    "Deterministic factual checks: "
                ).split(", ")
            ]
            lines.append(f"Q1: {' '.join(details)}")
        elif draft.question_no == 4 and "space claim does not match" in draft.reason:
            expected_space = (
                "O(n)" if "expected O(n)" in draft.reason else "the implementation"
            )
            lines.append(
                f"Q4: Your space claim conflicts with the code's {expected_space} "
                "space use; a professor will review it. Explain how the stack can "
                "grow with the input."
            )
        elif draft.status != "draft" or not draft.quote_ok:
            lines.append(
                f"Q{draft.question_no}: Thank you for submitting your answer. "
                "A professor will review it before any final mark is decided."
            )
        elif draft.question_no == 1:
            if q1_over_200_words:
                lines.append(
                    "Q1: We found no factual errors in your comparison of linked "
                    "lists and arrays, though your answer went over the 200-word "
                    "limit (a 3-mark penalty applies)."
                )
            else:
                lines.append(
                    "Q1: We found no factual errors in your comparison of linked "
                    "lists and arrays, and you stayed within the word limit. "
                    "Nicely done."
                )
        elif draft.status == "draft" and draft.quote_ok:
            lines.append(
                f"Q{draft.question_no}: Thank you for your explanation; the "
                "checked details are consistent with your answer. Nicely done."
            )
        else:
            lines.append(
                f"Q{draft.question_no}: Thank you for your answer. A professor "
                "will review it before feedback is finalized."
            )

    if len(lines) < 2:
        lines.append(
            "These suggestions are for review and do not assign a final mark."
        )
    return tuple(lines[:3])


def build_class_summary(
    drafts: Sequence[QuestionBandDraft], *, q1_over_limit_count: int
) -> tuple[str, ...]:
    """Count observed code/rule facts; no model-generated class trends are used."""
    not_in_place = 0
    no_stack = 0
    wrong_space_claim = 0
    unanswered = 0
    for draft in drafts:
        facts = _code_facts(draft)
        if draft.question_no == 2 and facts is not None:
            not_in_place += facts.get("in_place") is False
        elif draft.question_no == 3 and facts is not None:
            no_stack += facts.get("uses_stack") is False
        elif draft.question_no == 4 and "space claim does not match" in draft.reason:
            wrong_space_claim += 1
        if draft.band == "not_answered":
            unanswered += 1
    return (
        f"Answers not reversed in place: {not_in_place}.",
        f"Bracket answers without a detected stack: {no_stack}.",
        f"Q4 space claims that conflict with code: {wrong_space_claim}.",
        f"Q1 answers over the 200-word limit: {q1_over_limit_count}.",
        f"Explicitly unanswered questions: {unanswered}.",
    )


def save_feedback_draft(
    token: str,
    lines: Sequence[str],
    db_path: Path | None = None,
) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO feedback_drafts (token, lines_json)
            VALUES (?, ?)
            ON CONFLICT(token) DO UPDATE SET lines_json = excluded.lines_json
            """,
            (token, json.dumps(list(lines), ensure_ascii=False)),
        )


def get_feedback_draft(
    token: str, db_path: Path | None = None
) -> tuple[str, ...]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT lines_json FROM feedback_drafts WHERE token = ?", (token,)
        ).fetchone()
    return tuple(json.loads(row[0])) if row is not None else ()


def save_class_summary(
    lines: Sequence[str], db_path: Path | None = None
) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO feedback_class_summary (singleton, lines_json)
            VALUES (1, ?)
            ON CONFLICT(singleton) DO UPDATE SET lines_json = excluded.lines_json
            """,
            (json.dumps(list(lines), ensure_ascii=False),),
        )


def get_class_summary(db_path: Path | None = None) -> tuple[str, ...]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT lines_json FROM feedback_class_summary WHERE singleton = 1"
        ).fetchone()
    return tuple(json.loads(row[0])) if row is not None else ()
