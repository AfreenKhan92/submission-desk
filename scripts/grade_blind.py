"""Verify that blind export excludes identity data and blocks flagged answers."""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import sys
import tempfile
from contextlib import closing, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk import assessment_store, identity_store
from submission_desk.blind_export import export_to_blind_store, split_answer_text
from submission_desk.blind_view import list_assessable
from submission_desk.orchestrator import PipelineItem, run_pipeline
from submission_desk.schemas import Student
from submission_desk.states import State
from submission_desk.matcher import normalize_roll


def _read_roster(sample_dir: Path) -> list[Student]:
    """Load identity strings for the grader's raw-byte privacy check."""
    with (sample_dir / "class_list.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        return [Student.model_validate(row) for row in csv.DictReader(stream)]


def _item_for(results: list[PipelineItem], filename: str) -> PipelineItem:
    """Select a sample pipeline result by its payload filename."""
    return next(item for item in results if item.filename == filename)


def _roll_formats(student: Student) -> list[str]:
    """Generate the canonical, compact, spaced, and hyphenated roll forms."""
    normalized = normalize_roll(student.roll)
    if normalized is None:
        return [student.roll]
    department, year, number = normalized
    unpadded_number = str(int(number))
    return [
        f"{department}/{year}/{number}",
        f"{year}{department.lower()}{unpadded_number}",
        f"{department.lower()} {year} {unpadded_number}",
        f"{department}-{year}-{number}",
    ]


def _matches_raw_value(
    database_bytes: bytes, value: str, *, gender: bool = False
) -> bool:
    """Use whole-word scans for short values and genders, substring scans otherwise."""
    needle = value.casefold().encode("utf-8")
    haystack = database_bytes.lower()
    if len(value) > 3 and not gender:
        return needle in haystack
    pattern = re.compile(
        rb"(?<![A-Za-z0-9_])" + re.escape(needle) + rb"(?![A-Za-z0-9_])"
    )
    return pattern.search(haystack) is not None


def _identity_categories(
    roster: list[Student],
) -> dict[str, list[tuple[str, bool]]]:
    """Gather each student's identity strings by the requested scan category."""
    categories = {
        "full names": [],
        "name parts": [],
        "roll formats": [],
        "emails": [],
        "email local parts": [],
        "gender strings": [],
    }
    for student in roster:
        categories["full names"].append((student.name, False))
        categories["name parts"].extend(
            (part, False) for part in student.name.split()
        )
        categories["roll formats"].extend(
            (roll, False) for roll in _roll_formats(student)
        )
        categories["emails"].append((student.email, False))
        categories["email local parts"].append(
            (student.email.partition("@")[0], False)
        )
        categories["gender strings"].append((student.gender, True))
    return categories


def main() -> int:
    """Run isolated blind-export checks and print a privacy-safe report."""
    sample_dir = ROOT / "data" / "sample"
    roster = _read_roster(sample_dir)
    with tempfile.TemporaryDirectory(prefix="submission-desk-blind-") as directory:
        db_dir = Path(directory)
        paths = {
            "identity_db_path": db_dir / "identity.sqlite3",
            "submission_db_path": db_dir / "submissions.sqlite3",
            "assessment_db_path": db_dir / "assessment.sqlite3",
            "review_db_path": db_dir / "review.sqlite3",
            "audit_db_path": db_dir / "audit.sqlite3",
            "trace_path": db_dir / "trace.log",
        }
        with redirect_stdout(io.StringIO()):
            results = run_pipeline(sample_dir, assess_limit=0, **paths)

        assessment_path = paths["assessment_db_path"]
        database_bytes = assessment_path.read_bytes()
        categories = _identity_categories(roster)
        scan_results = {
            category: [
                value
                for value, is_gender in values
                if _matches_raw_value(
                    database_bytes, value, gender=is_gender
                )
            ]
            for category, values in categories.items()
        }
        total_hits = sum(len(values) for values in scan_results.values())
        latest_exported = [
            item
            for item in results
            if item.submission.state == State.READY_TO_ASSESS
            and item.submission.student_id.value is not None
            and item.submission.is_latest is True
        ]
        old_version = _item_for(results, "04_aarya_final.txt").submission
        latest_version = _item_for(results, "05_aarya_final_v2.txt").submission
        ambiguous = _item_for(results, "12_ambiguous_sender.txt").submission
        with closing(sqlite3.connect(paths["review_db_path"])) as connection:
            scrub_flags = connection.execute(
                """
                SELECT item_id, reason FROM review_queue
                WHERE kind = 'scrub_check' ORDER BY item_id
                """
            ).fetchall()
        flagged_tokens = {
            token
            for item_id, _ in scrub_flags
            if (
                token := identity_store.blind_export_token(
                    item_id.removesuffix(":scrub"),
                    paths["identity_db_path"],
                )
            )
            is not None
        }
        assessable_tokens = {
            answer.token for answer in list_assessable(assessment_path)
        }

        checks = [
            ("12 submissions processed", len(results) == 12),
            ("10 matched latest submissions exported", len(latest_exported) == 10),
            (
                "assessment rows contain no roster identity strings",
                total_hits == 0,
            ),
            (
                "only 40 per-question rows exported",
                assessment_store.answer_count(assessment_path) == 40,
            ),
            (
                "old version has no token mapping",
                identity_store.blind_export_token(
                    old_version.submission_id, paths["identity_db_path"]
                )
                is None,
            ),
            (
                "unmatched submission has no token mapping",
                ambiguous.student_id.value is None
                and identity_store.blind_export_token(
                    ambiguous.submission_id, paths["identity_db_path"]
                )
                is None,
            ),
            (
                "latest resubmission has a token mapping",
                identity_store.blind_export_token(
                    latest_version.submission_id, paths["identity_db_path"]
                )
                is not None,
            ),
            (
                "assessor view exposes only unflagged records",
                flagged_tokens.isdisjoint(assessable_tokens),
            ),
        ]

        trace_lines = paths["trace_path"].read_text(
            encoding="utf-8"
        ).splitlines()
        print("| Check | Result |")
        print("|---|---|")
        for name, passed in checks:
            print(f"| {name} | {'PASS' if passed else 'FAIL'} |")
        print("\nRaw-byte scan by identity category:")
        print("| Category | Checked | Hits |")
        print("|---|---:|---:|")
        for category, values in categories.items():
            print(
                f"| {category} | {len(values)} | "
                f"{len(scan_results[category])} |"
            )
        checked_total = sum(len(values) for values in categories.values())
        print(
            f"Total: checked={checked_total}; hits={total_hits}."
        )
        print("\nBlind-export trace lines:")
        for line in trace_lines:
            if " | blind_export | " in line:
                print(line)
        print("\nTA scrub-review queue:")
        if scrub_flags:
            results_by_id = {
                item.submission.submission_id: item.filename or "unknown"
                for item in results
            }
            for item_id, reason in scrub_flags:
                submission_id = item_id.removesuffix(":scrub")
                filename = results_by_id.get(submission_id, "unknown")
                print(
                    f"- {filename}: possible identifying text was flagged; "
                    f"{reason}"
                )
        else:
            print("- none")

    failed = [name for name, passed in checks if not passed]
    if failed:
        print(f"\nBlind grader failed: {', '.join(failed)}")
        return 1
    print("\nBlind grader passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
