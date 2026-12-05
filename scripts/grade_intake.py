"""Compare deterministic intake output to generated matcher-stage ground truth."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk.orchestrator import PipelineItem, run_pipeline

FieldComparison = tuple[str, Any, Any]


def _actual_file(item: PipelineItem) -> str:
    """Return a stable fixture filename for associating a pipeline result."""
    if item.filename is not None:
        return item.filename
    if item.submission.files:
        return Path(item.submission.files[0].path).name
    return item.submission.source_message_id or item.submission.submission_id


def _comparisons(
    item: PipelineItem | None, expected: dict[str, Any]
) -> list[FieldComparison]:
    """Build the complete field-by-field comparison used by the grader."""
    if item is None:
        actual_values: dict[str, Any] = {
            "student_id": "<missing>",
            "on_time": "<missing>",
            "version": "<missing>",
            "is_latest": "<missing>",
            "state": "<missing>",
        }
        actual_values.update(
            {f"Q{question_no}": "<missing>" for question_no in range(1, 5)}
        )
    else:
        submission = item.submission
        actual_values = {
            "student_id": submission.student_id.value,
            "on_time": submission.on_time.value,
            "version": submission.version,
            "is_latest": submission.is_latest,
            "state": submission.state.value,
        }
        actual_values.update(
            {
                f"Q{question_no}": (
                    submission.questions_answered[question_no].value
                    if question_no in submission.questions_answered
                    else None
                )
                for question_no in range(1, 5)
            }
        )

    expected_values: dict[str, Any] = {
        "student_id": expected["expected_student_after_matcher"],
        "on_time": expected["on_time"],
        "version": expected["version"],
        "is_latest": expected["is_latest"],
        "state": expected["expected_state"],
    }
    expected_values.update(
        {
            f"Q{question_no}": expected["questions_answered"].get(
                str(question_no)
            )
            for question_no in range(1, 5)
        }
    )
    comparisons = [
        (field_name, expected_values[field_name], actual_values[field_name])
        for field_name in (
            "student_id",
            "on_time",
            "version",
            "is_latest",
            "Q1",
            "Q2",
            "Q3",
            "Q4",
            "state",
        )
    ]

    if item is not None and expected["expected_student_after_matcher"] is None:
        expected_candidates = expected["expected_candidate_student_ids"]
        candidate_ids = {
            candidate.student_id for candidate in item.match.candidates
        }
        true_student_id = expected["true_student_id"]
        comparisons.append(
            (
                "candidate_contains_true_student",
                true_student_id in expected_candidates,
                true_student_id in candidate_ids,
            )
        )
    return comparisons


def _display(value: Any) -> str:
    """Render nulls and booleans unambiguously in the comparison table."""
    return json.dumps(value, ensure_ascii=False)


def _run_grade(
    sample_dir: Path, trace_path: Path
) -> list[tuple[str, list[FieldComparison]]]:
    """Run the pipeline with isolated stores and compare every requested field."""
    expected_document = json.loads(
        (sample_dir / "expected.json").read_text(encoding="utf-8")
    )
    expected_rows = expected_document["submissions"]
    with tempfile.TemporaryDirectory(prefix="submission-desk-grade-") as directory:
        database_dir = Path(directory)
        results = run_pipeline(
            sample_dir,
            assess_limit=0,
            identity_db_path=database_dir / "identity.sqlite3",
            submission_db_path=database_dir / "submissions.sqlite3",
            assessment_db_path=database_dir / "assessment.sqlite3",
            review_db_path=database_dir / "review.sqlite3",
            audit_db_path=database_dir / "audit.sqlite3",
            trace_path=trace_path,
        )

    result_by_file = {_actual_file(item): item for item in results}
    return [
        (
            row["file"],
            _comparisons(result_by_file.get(row["file"]), row),
        )
        for row in expected_rows
    ]


def main() -> int:
    """Print every expected/actual field and return failure for any mismatch."""
    sample_dir = ROOT / "data" / "sample"
    compared_rows = _run_grade(sample_dir, ROOT / "trace.log")

    print("\n| Submission | Field | Expected | Actual | Result |")
    print("|---|---|---|---|---|")
    passed_submissions = 0
    for file_name, comparisons in compared_rows:
        passed = True
        for field_name, expected_value, actual_value in comparisons:
            field_passed = expected_value == actual_value
            passed = passed and field_passed
            result = "PASS" if field_passed else "FAIL"
            print(
                f"| `{file_name}` | {field_name} | "
                f"`{_display(expected_value)}` | `{_display(actual_value)}` | "
                f"{result} |"
            )
        if passed:
            passed_submissions += 1

    total = len(compared_rows)
    print(f"\nTotal: {passed_submissions}/{total} submissions passed.")
    return 0 if passed_submissions == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
