"""Grade CS201 draft bands and help routes against owner-sourced references."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.approve import DEFAULT_DB_DIR, list_drafts
from submission_desk.help_agent import run_help_desk

TRUTH_DIR = ROOT / "data" / "cs201_truth"


def _format_result(actual: str, expected: str, passed: bool) -> str:
    return "PASS" if passed else f"FAIL (expected {expected}; got {actual})"


def build_report(
    draft_summaries: list[dict],
    help_outcomes: list,
    *,
    truth_dir: Path = TRUTH_DIR,
) -> str:
    """Compare only explicitly owner-referenced entries and expose all misses."""
    expected_bands = [
        item
        for item in json.loads(
        (truth_dir / "expected_bands.json").read_text(encoding="utf-8")
        )["assessments"]
        if item.get("reference_by_owner") is True
    ]
    expected_help = [
        item
        for item in json.loads(
        (truth_dir / "expected_help.json").read_text(encoding="utf-8")
        )["questions"]
        if item.get("reference_by_owner") is True
    ]
    drafts_by_label = {
        summary["student_name"].split()[0].casefold(): summary
        for summary in draft_summaries
    }
    outcomes_by_id = {outcome.question_id: outcome for outcome in help_outcomes}
    lines = [
        "| Assessment | Question | Expected band(s) | Actual band/status | Result |",
        "|---|---:|---|---|---|",
    ]
    passed = 0
    total = 0
    for expected in expected_bands:
        summary = drafts_by_label.get(expected["student_label"].casefold())
        actual = next(
            (
                draft
                for draft in summary["questions"]
                if draft.question_no == expected["question_no"]
            ),
            None,
        ) if summary is not None else None
        accepted = expected.get("accepted_bands", [])
        actual_text = (
            f"{actual.band}/{actual.status}" if actual is not None else "missing"
        )
        matches = actual is not None and (
            not accepted or actual.band in accepted
        )
        accepted_statuses = expected.get("accepted_statuses", [])
        if actual is not None and accepted_statuses:
            matches = matches or actual.status in accepted_statuses
        if "expected_status" in expected:
            matches = matches and actual.status == expected["expected_status"]
        total += 1
        passed += int(matches)
        expected_text = ", ".join(accepted) if accepted else "any band"
        if accepted_statuses:
            expected_text += " or " + ", ".join(accepted_statuses)
        if "expected_status" in expected:
            expected_text += f" / {expected['expected_status']}"
        lines.append(
            f"| {expected['student_label']} | Q{expected['question_no']} | "
            f"{expected_text} | {actual_text} | "
            f"{_format_result(actual_text, expected_text, matches)} |"
        )

    lines.extend(
        [
            "",
            "| Help question | Expected route/content | Actual route/content | Result |",
            "|---|---|---|---|",
        ]
    )
    for expected in expected_help:
        actual = outcomes_by_id.get(expected["question_id"])
        actual_text = (
            f"{actual.route}: {actual.answer_or_route}" if actual else "missing"
        )
        matches = actual is not None and actual.route == expected["route"]
        if actual is not None:
            answer = actual.answer_or_route.casefold()
            matches = matches and all(
                phrase.casefold() in answer
                for phrase in expected["must_contain"]
            )
        expected_text = expected["route"]
        if expected["must_contain"]:
            expected_text += ": " + "; ".join(expected["must_contain"])
        total += 1
        passed += int(matches)
        lines.append(
            f"| {expected['question_id']} | {expected_text} | "
            f"{actual_text} | {_format_result(actual_text, expected_text, matches)} |"
        )
    rate = (passed / total * 100.0) if total else 0.0
    lines.extend(
        [
            "",
            f"Overall reference agreement: **{passed}/{total} ({rate:.1f}%)**.",
            "The assessor reference covers 4 students only.",
            "The listed failures remain visible; no reference entries are changed by grading.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument(
        "--runtime-dir", type=Path, default=ROOT / "data" / "runtime" / "cs201"
    )
    args = parser.parse_args()
    outcomes = run_help_desk(
        args.runtime_dir / "course_notes.md",
        ROOT / "data" / "cs201" / "student_questions.csv",
        cache_db_path=args.db_dir / "llm_cache.sqlite3",
        review_db_path=args.db_dir / "review.sqlite3",
        audit_db_path=args.db_dir / "audit.sqlite3",
    )
    report = build_report(list_drafts(args.db_dir), outcomes)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
