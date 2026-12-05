"""Check whether extracted Q2 and Q3 code sections in data/runtime/cs201 parse via ast."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk.headings import split_answer_text
from submission_desk.intake import submission_path_for_meta


def _check_section(code: str | None) -> tuple[str, tuple[int | None, str] | None]:
    """Parse a section with ast.parse without executing any code."""
    if code is None:
        return "MISSING", None
    try:
        ast.parse(code)
    except SyntaxError as error:
        lines = code.splitlines()
        line_no = error.lineno
        failing_line = (
            lines[line_no - 1]
            if line_no is not None and 1 <= line_no <= len(lines)
            else ""
        )
        return "NO", (line_no, failing_line)
    return "YES", None


def main() -> int:
    """Parse Q2 and Q3 for every submission in data/runtime/cs201 and print a table."""
    submissions_dir = ROOT / "data" / "runtime" / "cs201" / "submissions"
    meta_paths = sorted(submissions_dir.glob("*.meta.json"))
    pdf_failures: list[tuple[str, str, int | None, str]] = []

    print("| file | Q2 parses | Q3 parses | source type |")
    print("|---|---|---|---|")
    for meta_path in meta_paths:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        original_filename = meta["original_filename"]
        source_type = Path(original_filename).suffix.lstrip(".").lower()
        payload_path = submission_path_for_meta(meta_path)
        text = payload_path.read_text(encoding="utf-8")
        sections = split_answer_text(text)

        q2_status, q2_err = _check_section(sections.get(2))
        q3_status, q3_err = _check_section(sections.get(3))

        if source_type == "pdf":
            if q2_err is not None:
                pdf_failures.append((original_filename, "Q2", q2_err[0], q2_err[1]))
            if q3_err is not None:
                pdf_failures.append((original_filename, "Q3", q3_err[0], q3_err[1]))

        print(f"| `{original_filename}` | {q2_status} | {q3_status} | {source_type} |")

    if pdf_failures:
        print("\nPDF parse failures:")
        for fname, question, line_no, line_text in pdf_failures:
            print(f"- `{fname}` {question} line {line_no}: `{line_text}`")
    else:
        print("\nPDF parse failures: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
