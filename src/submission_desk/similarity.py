"""Word 5-gram shingle similarity check after stripping given assignment scaffolding."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from submission_desk import review_queue
from submission_desk.headings import split_answer_text
from submission_desk.intake import submission_path_for_meta
from submission_desk.orchestrator import PipelineItem

# Chosen above the highest non-overlapping code-scaffold pair (0.1522) and below
# Sayan/Ankita (0.1883) after stripping Node, from_list, and to_list.
DEFAULT_JACCARD_THRESHOLD = 0.17
SCAFFOLD_HEADER_PATTERN = re.compile(
    r"^(?:class\s+Node\b|def\s+(?:from_list|to_list)\b)"
)


@dataclass(frozen=True)
class OverlappingPassage:
    """Side-by-side passages from two submissions sharing 5-gram shingles."""

    question_no: int
    passage_a: str
    passage_b: str


@dataclass(frozen=True)
class SimilarityFlag:
    """One flagged submission pair queued for professor review."""

    file_a: str
    file_b: str
    student_a: str | None
    student_b: str | None
    score: float
    passages: tuple[OverlappingPassage, ...]
    note: str = "overlap, professor to review"


def strip_scaffolding(text: str) -> str:
    """Strip the given Node class and from_list/to_list helper functions."""
    kept: list[str] = []
    skip_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if SCAFFOLD_HEADER_PATTERN.match(stripped):
            skip_block = True
            continue
        if skip_block:
            if stripped and not line.startswith((" ", "\t")):
                skip_block = False
            else:
                continue
        kept.append(line)
    return "\n".join(kept)


def normalize_for_shingles(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric/underscore word tokens."""
    return re.findall(r"[a-z0-9_]+", text.casefold())


def word_shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Build word n-gram shingles from normalized text."""
    tokens = normalize_for_shingles(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    """Compute Jaccard similarity between two shingle sets."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _side_by_side_passages(
    sections_a: dict[int, str], sections_b: dict[int, str], n: int = 5
) -> tuple[OverlappingPassage, ...]:
    """Extract side-by-side lines/passages per question that share 5-gram shingles."""
    passages: list[OverlappingPassage] = []
    for q_no in sorted(set(sections_a) & set(sections_b)):
        text_a = strip_scaffolding(sections_a[q_no]).strip()
        text_b = strip_scaffolding(sections_b[q_no]).strip()
        sh_a = word_shingles(text_a, n=n)
        sh_b = word_shingles(text_b, n=n)
        shared = sh_a & sh_b
        if not shared:
            continue
        lines_a = [
            line.strip()
            for line in text_a.splitlines()
            if line.strip() and (word_shingles(line, n=n) & shared)
        ]
        lines_b = [
            line.strip()
            for line in text_b.splitlines()
            if line.strip() and (word_shingles(line, n=n) & shared)
        ]
        excerpt_a = "\n".join(lines_a) if lines_a else text_a
        excerpt_b = "\n".join(lines_b) if lines_b else text_b
        passages.append(
            OverlappingPassage(
                question_no=q_no,
                passage_a=excerpt_a,
                passage_b=excerpt_b,
            )
        )
    return tuple(passages)


def detect_similarity_from_items(
    items: Sequence[PipelineItem],
    *,
    threshold: float = DEFAULT_JACCARD_THRESHOLD,
    n: int = 5,
    review_db_path: Path | None = None,
) -> list[SimilarityFlag]:
    """Compare latest submissions across distinct students using 5-gram Jaccard."""
    eligible = [
        item
        for item in items
        if item.submission.is_latest is not False
        and item.submission.extracted_text is not None
    ]
    prepared: list[tuple[str, str | None, dict[int, str], set[tuple[str, ...]]]] = []
    for item in eligible:
        fname = (
            item.submission.files[0].original_filename
            if item.submission.files
            else (item.filename or item.submission.submission_id)
        )
        sid = item.submission.student_id.value
        secs = split_answer_text(item.submission.extracted_text or "")
        combined = "\n".join(
            strip_scaffolding(body) for _, body in sorted(secs.items())
        )
        prepared.append((fname, sid, secs, word_shingles(combined, n=n)))

    flags: list[SimilarityFlag] = []
    for idx in range(len(prepared)):
        file_a, sid_a, secs_a, sh_a = prepared[idx]
        for jdx in range(idx + 1, len(prepared)):
            file_b, sid_b, secs_b, sh_b = prepared[jdx]
            if sid_a is not None and sid_a == sid_b:
                continue
            score = jaccard_similarity(sh_a, sh_b)
            if score >= threshold:
                passages = _side_by_side_passages(secs_a, secs_b, n=n)
                pair_id = f"similarity:{min(file_a, file_b)}:{max(file_a, file_b)}"
                reason = (
                    f"{file_a} <-> {file_b} (Jaccard={score:.4f}): "
                    "overlap, professor to review"
                )
                review_queue.add_item(
                    pair_id, "similarity_check", reason, review_db_path
                )
                flags.append(
                    SimilarityFlag(
                        file_a=file_a,
                        file_b=file_b,
                        student_a=sid_a,
                        student_b=sid_b,
                        score=score,
                        passages=passages,
                    )
                )
    return flags


def detect_similarity_in_dir(
    runtime_dir: Path,
    *,
    threshold: float = DEFAULT_JACCARD_THRESHOLD,
    n: int = 5,
    review_db_path: Path | None = None,
) -> list[SimilarityFlag]:
    """Compare submissions directly from a runtime directory (skipping v1 if superseded)."""
    submissions_dir = Path(runtime_dir) / "submissions"
    docs: list[tuple[str, str, dict[int, str], set[tuple[str, ...]]]] = []
    for meta_path in sorted(submissions_dir.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fname = meta["original_filename"]
        sender = meta.get("raw_sender_or_email_header", "")
        text = submission_path_for_meta(meta_path).read_text(encoding="utf-8")
        secs = split_answer_text(text)
        combined = "\n".join(
            strip_scaffolding(body) for _, body in sorted(secs.items())
        )
        docs.append((fname, sender, secs, word_shingles(combined, n=n)))

    # Keep only latest per sender when portal emails match multiple versions
    by_sender: dict[str, list[int]] = {}
    for idx, (_, sender, _, _) in enumerate(docs):
        if sender.startswith("portal account:"):
            by_sender.setdefault(sender, []).append(idx)
    skip_indices: set[int] = set()
    for indices in by_sender.values():
        if len(indices) > 1:
            # Skip earlier versions without '_corrected' if a later one exists
            for idx in indices[:-1]:
                skip_indices.add(idx)

    flags: list[SimilarityFlag] = []
    for idx in range(len(docs)):
        if idx in skip_indices:
            continue
        file_a, sender_a, secs_a, sh_a = docs[idx]
        for jdx in range(idx + 1, len(docs)):
            if jdx in skip_indices:
                continue
            file_b, sender_b, secs_b, sh_b = docs[jdx]
            if sender_a and sender_a == sender_b:
                continue
            score = jaccard_similarity(sh_a, sh_b)
            if score >= threshold:
                passages = _side_by_side_passages(secs_a, secs_b, n=n)
                pair_id = f"similarity:{min(file_a, file_b)}:{max(file_a, file_b)}"
                reason = (
                    f"{file_a} <-> {file_b} (Jaccard={score:.4f}): "
                    "overlap, professor to review"
                )
                review_queue.add_item(
                    pair_id, "similarity_check", reason, review_db_path
                )
                flags.append(
                    SimilarityFlag(
                        file_a=file_a,
                        file_b=file_b,
                        student_a=None,
                        student_b=None,
                        score=score,
                        passages=passages,
                    )
                )
    return flags


def format_similarity_report(flags: Sequence[SimilarityFlag]) -> str:
    """Format flagged pairs and side-by-side overlapping passages."""
    if not flags:
        return "No submission pairs above similarity threshold."
    blocks: list[str] = []
    for flag in flags:
        blocks.append(
            f"- **{flag.file_a}** ({flag.student_a or 'unmatched'}) <-> "
            f"**{flag.file_b}** ({flag.student_b or 'unmatched'}): "
            f"Jaccard={flag.score:.4f} — {flag.note}"
        )
        for passage in flag.passages:
            blocks.append(f"  Q{passage.question_no} side-by-side:")
            blocks.append(f"    [{flag.file_a}]: {passage.passage_a}")
            blocks.append(f"    [{flag.file_b}]: {passage.passage_b}")
    return "\n".join(blocks)


if __name__ == "__main__":
    import tempfile

    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="sd-sim-") as tmp:
        matches = detect_similarity_in_dir(
            root / "data" / "runtime" / "cs201",
            review_db_path=Path(tmp) / "review.sqlite3",
        )
    print(format_similarity_report(matches))
