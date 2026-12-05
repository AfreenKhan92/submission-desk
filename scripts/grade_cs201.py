"""Build CS201 runtime fixtures, run the pipeline, and grade against expected truth."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.build_cs201_runtime import build as build_cs201_runtime
from submission_desk.orchestrator import PipelineItem, run_pipeline


def _original_filename(item: PipelineItem) -> str:
    """Return the original submission filename used as the truth key."""
    if item.submission.files:
        return item.submission.files[0].original_filename
    if item.filename is not None:
        return item.filename
    return item.submission.source_message_id or item.submission.submission_id


def _display(value: Any) -> str:
    """Render values compactly and unambiguously in markdown table cells."""
    return json.dumps(value, ensure_ascii=False)


def _actual_field_map(item: PipelineItem | None) -> dict[str, Any]:
    """Extract comparable fields from a PipelineItem."""
    if item is None:
        values: dict[str, Any] = {
            "student_id": "<missing>",
            "on_time": "<missing>",
            "late_penalty_pct": "<missing>",
            "version": "<missing>",
            "is_latest": "<missing>",
            "state": "<missing>",
            "q1_over_200_words": "<missing>",
            "flags": [],
            "candidates": [],
        }
        for question_no in range(1, 5):
            values[f"Q{question_no}"] = "<missing>"
        return values

    submission = item.submission
    values = {
        "student_id": submission.student_id.value,
        "on_time": submission.on_time.value,
        "late_penalty_pct": item.lateness.penalty_pct if item.lateness is not None else None,
        "version": submission.version,
        "is_latest": submission.is_latest,
        "state": submission.state.value,
        "q1_over_200_words": "q1_over_200_words" in item.flags,
        "flags": list(item.flags),
        "candidates": [candidate.student_id for candidate in item.match.candidates],
    }
    for question_no in range(1, 5):
        values[f"Q{question_no}"] = (
            submission.questions_answered[question_no].value
            if question_no in submission.questions_answered
            else None
        )
    return values


def _rows_for_submission(
    item: PipelineItem | None, expected: dict[str, Any]
) -> list[tuple[str, Any, Any, str]]:
    """Build (field, expected, actual, status) rows for one truth entry."""
    actual = _actual_field_map(item)
    rows: list[tuple[str, Any, Any, str]] = []

    def add_check(field_name: str, expected_val: Any, actual_val: Any) -> None:
        status = "PASS" if expected_val == actual_val else "FAIL"
        rows.append((field_name, expected_val, actual_val, status))

    add_check("student_id", expected["student_id"], actual["student_id"])

    if "candidate_contains" in expected:
        target_roll = expected["candidate_contains"]
        candidates = actual["candidates"]
        status = "PASS" if target_roll in candidates else "FAIL"
        rows.append(("candidate_contains", target_roll, candidates, status))

    if "on_time" in expected:
        add_check("on_time", expected["on_time"], actual["on_time"])
    if "late_penalty_pct" in expected:
        add_check("late_penalty_pct", expected["late_penalty_pct"], actual["late_penalty_pct"])

    add_check("version", expected["version"], actual["version"])
    add_check("is_latest", expected["is_latest"], actual["is_latest"])

    for question_no in range(1, 5):
        add_check(
            f"Q{question_no}",
            expected["questions_answered"].get(str(question_no)),
            actual[f"Q{question_no}"],
        )

    if "q1_over_200_words" in expected:
        add_check(
            "q1_over_200_words",
            expected["q1_over_200_words"],
            actual["q1_over_200_words"],
        )

    add_check("state", expected["state"], actual["state"])

    for key, decision_note in expected.items():
        if key.endswith("_decide"):
            base_field = key[: -len("_decide")]
            if base_field == "on_time":
                dispute_flags = [
                    flag
                    for flag in actual["flags"]
                    if flag
                    in {
                        "channel_not_accepted",
                        "unverified_sender",
                        "portal_log_conflicts_with_outage_claim",
                    }
                ]
                assert actual["on_time"] is None, (
                    f"{expected['file']}: expected on_time=None for _decide row, "
                    f"got {actual['on_time']!r}"
                )
                assert actual["late_penalty_pct"] is None, (
                    f"{expected['file']}: expected late_penalty_pct=None for _decide row, "
                    f"got {actual['late_penalty_pct']!r}"
                )
                assert dispute_flags, (
                    f"{expected['file']}: expected a deadline dispute flag, "
                    f"got {actual['flags']!r}"
                )
                actual_val: Any = {
                    "on_time": actual["on_time"],
                    "late_penalty_pct": actual["late_penalty_pct"],
                    "flags": actual["flags"],
                }
            else:
                actual_val = actual.get(base_field)
            rows.append((key, decision_note, actual_val, "NEEDS HUMAN DECISION"))

    return rows


def main() -> int:
    """Build runtime pack, run pipeline, print markdown grade table and missing list."""
    pack_dir = ROOT / "data" / "cs201"
    runtime_dir = ROOT / "data" / "runtime" / "cs201"
    truth_path = ROOT / "data" / "cs201_truth" / "expected.json"

    build_cs201_runtime(pack_dir, runtime_dir)

    with tempfile.TemporaryDirectory(prefix="submission-desk-cs201-") as directory:
        db_dir = Path(directory)
        results = run_pipeline(
            runtime_dir,
            assess_limit=0,
            identity_db_path=db_dir / "identity.sqlite3",
            submission_db_path=db_dir / "submissions.sqlite3",
            assessment_db_path=db_dir / "assessment.sqlite3",
            review_db_path=db_dir / "review.sqlite3",
            audit_db_path=db_dir / "audit.sqlite3",
            trace_path=db_dir / "trace.log",
        )

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    by_original = {_original_filename(item): item for item in results}

    print("\n| Submission | Field | Expected | Actual | Result |")
    print("|---|---|---|---|---|")
    passed_submissions = 0
    any_failed = False
    decision_count = 0

    for entry in truth["submissions"]:
        file_name = entry["file"]
        rows = _rows_for_submission(by_original.get(file_name), entry)
        submission_passed = True
        for field_name, expected_val, actual_val, status in rows:
            if status == "FAIL":
                submission_passed = False
                any_failed = True
            elif status == "NEEDS HUMAN DECISION":
                decision_count += 1
            print(
                f"| `{file_name}` | {field_name} | "
                f"`{_display(expected_val)}` | `{_display(actual_val)}` | "
                f"{status} |"
            )
        if submission_passed:
            passed_submissions += 1

    total = len(truth["submissions"])
    print(
        f"\nTotal: {passed_submissions}/{total} submissions passed all decided fields "
        f"({decision_count} field(s) marked NEEDS HUMAN DECISION)."
    )

    matched_ids = {
        item.submission.student_id.value
        for item in results
        if item.submission.student_id.value is not None
    }
    pending_items = [
        item for item in results if item.submission.student_id.value is None
    ]
    with (runtime_dir / "class_list.csv").open(encoding="utf-8", newline="") as stream:
        roster = list(csv.DictReader(stream))
    roster_by_id = {row["student_id"]: row for row in roster}

    pending_primary_ids = {
        item.match.candidates[0].student_id
        for item in pending_items
        if item.match.candidates
    }
    all_pending_candidate_ids = {
        candidate.student_id
        for item in pending_items
        for candidate in item.match.candidates
    }
    never_submitted = [
        row
        for row in roster
        if row["student_id"] not in matched_ids
        and row["student_id"] not in pending_primary_ids
    ]

    print(f"\nMatched students: {len(matched_ids)}/{len(roster)}")

    print(f"\nPending human match ({len(pending_items)}):")
    for item in pending_items:
        fname = _original_filename(item)
        cand_labels = [
            f"{c.student_id} {roster_by_id[c.student_id]['name']}"
            if c.student_id in roster_by_id
            else c.student_id
            for c in item.match.candidates
        ]
        print(f"- `{fname}`: candidates={cand_labels}")

    print(f"\nNever submitted ({len(never_submitted)}):")
    for row in never_submitted:
        sid = row["student_id"]
        notes: list[str] = []
        if sid == "CSE/22/015":
            notes.append("asked a help question after the deadline, no submission")
        elif sid in all_pending_candidate_ids:
            notes.append("secondary name candidate on a pending submission")
        suffix = f" ({'; '.join(notes)})" if notes else ""
        print(f"- {sid} {row['name']} (Section {row['section']}){suffix}")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
