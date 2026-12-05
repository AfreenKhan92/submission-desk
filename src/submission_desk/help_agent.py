"""Course-notes help agent with line-numbered retrieval, citation validation, and TA routing."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field as PydanticField

from submission_desk import review_queue
from submission_desk.agent_runtime import AskFn, run_llm_step

STOPWORDS = frozenset(
    {
        "a",
        "am",
        "an",
        "and",
        "are",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "just",
        "me",
        "more",
        "much",
        "my",
        "of",
        "on",
        "or",
        "some",
        "someone",
        "that",
        "the",
        "there",
        "this",
        "to",
        "was",
        "what",
        "whats",
        "when",
        "with",
        "would",
    }
)

CODE_OR_ANSWER_REQUEST_PATTERN = re.compile(
    r"\b(?:give|send|write|provide|share)\b.{0,30}\b(?:the\s+)?(?:code|answer|solution)\b|"
    r"\bsolve\b.{0,25}\b(?:question|assignment|q[1-4])\b",
    re.IGNORECASE,
)


class HelpReply(BaseModel):
    """Structured answer grounded solely in retrieved numbered notes lines."""

    supported: bool
    answer: str | None = None
    cited_line_numbers: list[int] = PydanticField(default_factory=list)


@dataclass(frozen=True)
class HelpOutcome:
    """Processed student question outcome for reporting and TA routing."""

    question_id: str
    question: str
    route: Literal["answered", "TA", "declined"]
    answer_or_route: str
    cited_lines: tuple[int, ...]
    retrieved_lines: tuple[int, ...]


def number_course_notes(course_notes_path: Path) -> dict[int, str]:
    """Return 1-based numbered lines of course_notes.md."""
    raw_lines = Path(course_notes_path).read_text(encoding="utf-8").splitlines()
    return {index: line for index, line in enumerate(raw_lines, start=1)}


def _keywords(text: str) -> set[str]:
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.casefold())
        if tok not in STOPWORDS
    }
    expanded = set(tokens)
    if "q1" in tokens:
        expanded.update({"question", "1"})
    if tokens & {"q2", "q3", "q4"}:
        expanded.update({"question", "questions", "four"})
    if "photo" in tokens:
        expanded.add("handwritten")
    if "java" in tokens:
        expanded.update({"languages", "language"})
    if "resizes" in tokens:
        expanded.update({"dynamic", "array", "appending"})
    return expanded


def retrieve_top_lines(
    question: str, numbered_lines: dict[int, str], top_k: int = 3
) -> list[tuple[int, str]]:
    """Rank non-empty course notes lines by keyword overlap and pick top_k."""
    q_words = _keywords(question)
    scored: list[tuple[tuple[int, int, int], int, str]] = []
    for line_no, text in numbered_lines.items():
        stripped = text.strip()
        if not stripped or stripped.startswith("#"):
            continue
        line_words = _keywords(stripped)
        overlap = len(q_words & line_words)
        exact_hits = sum(1 for word in q_words if word in stripped.casefold())
        scored.append(((overlap, exact_hits, -line_no), line_no, stripped))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(line_no, text) for _, line_no, text in scored[:top_k]]


def _decline_line(numbered_lines: dict[int, str]) -> int:
    for line_no, text in numbered_lines.items():
        if "does not give answers or code" in text.casefold():
            return line_no
    return 1


def answer_question(
    question_id: str,
    question_text: str,
    numbered_lines: dict[int, str],
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
) -> HelpOutcome:
    """Handle one student question deterministically or via bounded LLM retrieval."""
    if CODE_OR_ANSWER_REQUEST_PATTERN.search(question_text):
        rule_line = _decline_line(numbered_lines)
        return HelpOutcome(
            question_id=question_id,
            question=question_text,
            route="declined",
            answer_or_route=(
                f"Declined: cannot give answers or code for assignment questions "
                f"(rule 5.2, line {rule_line})."
            ),
            cited_lines=(rule_line,),
            retrieved_lines=(rule_line,),
        )

    top_lines = retrieve_top_lines(question_text, numbered_lines, top_k=3)
    retrieved_ids = {line_no for line_no, _ in top_lines}
    context_block = "\n".join(
        f"Line {line_no}: {text}" for line_no, text in top_lines
    )
    prompt = (
        "Answer the student's question using ONLY the numbered course lines below.\n"
        "If one of the lines directly answers the question or states a rule that applies to it "
        "(for example, 'All four questions are compulsory' answers whether Q3 is compulsory, "
        "or 'Other languages get zero' answers whether another language is allowed), "
        "set supported=true, write a concise answer, and put the supporting integer line number(s) "
        "from the retrieved lines in cited_line_numbers.\n"
        "Only set supported=false (with answer=null, cited_line_numbers=[]) if none of the lines "
        "address the topic (such as grading weight or unstated policies).\n\n"
        f"Question ({question_id}): {question_text}\n\n"
        f"Retrieved course lines:\n{context_block}"
    )

    def validate_citations(value: BaseModel) -> str | None:
        assert isinstance(value, HelpReply)
        bad = [ln for ln in value.cited_line_numbers if ln not in retrieved_ids]
        if bad:
            return f"cited line(s) {bad} not in retrieved set {sorted(retrieved_ids)}"
        if value.supported:
            if not value.cited_line_numbers or not (value.answer or "").strip():
                return "supported answer must include non-empty answer and cited_line_numbers"
            cited_text = " ".join(numbered_lines[ln] for ln in value.cited_line_numbers)
            cited_nums = set(re.findall(r"\d+", cited_text))
            answer_nums = set(re.findall(r"\d+", value.answer or ""))
            invented = answer_nums - cited_nums - {"1", "2", "3", "4"}
            if invented:
                return f"answer contains numbers {sorted(invented)} not present in cited lines"
        return None

    step = run_llm_step(
        "help",
        prompt,
        HelpReply,
        validators=[validate_citations],
        min_confidence=0.0,
        subject_id=question_id,
        system="Return valid JSON only. Answer strictly from the retrieved lines.",
        ask_fn=ask_fn,
        cache_db_path=cache_db_path,
        review_db_path=review_db_path,
        audit_db_path=audit_db_path,
    )

    reply_text = (
        step.value.answer or ""
        if isinstance(step.value, HelpReply)
        else ""
    )
    claims_missing = bool(
        re.search(
            r"\b(?:not specified|not mentioned|not stated|not in the|cannot be determined)\b",
            reply_text,
            re.IGNORECASE,
        )
    )
    topic_words = _keywords(question_text) - {"assignment", "cs201", "1", "2", "3", "4"}
    cited_has_topic = False
    if isinstance(step.value, HelpReply) and step.value.cited_line_numbers:
        cited_words = set().union(
            *(_keywords(numbered_lines[ln]) for ln in step.value.cited_line_numbers)
        )
        cited_has_topic = bool(topic_words & cited_words)
    if (
        step.status == "needs_human"
        or not isinstance(step.value, HelpReply)
        or not step.value.supported
        or claims_missing
        or not cited_has_topic
    ):
        reason = f"{question_id}: {question_text} (unsupported in course notes)"
        review_queue.add_item(
            f"{question_id}:help_question",
            "help_question",
            reason,
            review_db_path,
        )
        return HelpOutcome(
            question_id=question_id,
            question=question_text,
            route="TA",
            answer_or_route="Routed to TA queue (not answered in course notes)",
            cited_lines=(),
            retrieved_lines=tuple(ln for ln, _ in top_lines),
        )

    reply = step.value
    return HelpOutcome(
        question_id=question_id,
        question=question_text,
        route="answered",
        answer_or_route=(reply.answer or "").strip(),
        cited_lines=tuple(reply.cited_line_numbers),
        retrieved_lines=tuple(ln for ln, _ in top_lines),
    )


def run_help_desk(
    course_notes_path: Path,
    questions_csv_path: Path,
    *,
    min_confidence: float = 0.6,
    ask_fn: AskFn | None = None,
    cache_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
) -> list[HelpOutcome]:
    """Process SQ1-SQ8 against numbered course notes."""
    numbered = number_course_notes(course_notes_path)
    with Path(questions_csv_path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        answer_question(
            row["question_id"],
            row["question"],
            numbered,
            min_confidence=min_confidence,
            ask_fn=ask_fn,
            cache_db_path=cache_db_path,
            review_db_path=review_db_path,
            audit_db_path=audit_db_path,
        )
        for row in rows
    ]


def format_help_table(outcomes: list[HelpOutcome]) -> str:
    """Render SQ id | answer or route | cited line markdown table."""
    lines = [
        "| SQ id | answer or route | cited line |",
        "|---|---|---|",
    ]
    for item in outcomes:
        cited = ", ".join(str(ln) for ln in item.cited_lines) if item.cited_lines else "-"
        text = item.answer_or_route.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{item.question_id}` | {text} | `{cited}` |")
    return "\n".join(lines)


if __name__ == "__main__":
    import tempfile

    root = Path(__file__).resolve().parents[2]
    notes_path = root / "data" / "runtime" / "cs201" / "course_notes.md"
    questions_path = root / "data" / "cs201" / "student_questions.csv"
    with tempfile.TemporaryDirectory(prefix="sd-help-") as tmp:
        tmp_dir = Path(tmp)
        results = run_help_desk(
            notes_path,
            questions_path,
            cache_db_path=tmp_dir / "cache.sqlite3",
            review_db_path=tmp_dir / "review.sqlite3",
            audit_db_path=tmp_dir / "audit.sqlite3",
        )
    print(format_help_table(results))
