"""Compare saved anonymous assessor results with the sample criterion gold labels."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk.blind_export import split_answer_text
from submission_desk.llm_client import RETRY_COUNT

GOLD_VERDICTS = ("met", "not_met")
RESULT_VERDICTS = ("met", "no_evidence", "unclear")
PASS_VERDICTS = {"met", "no_evidence"}
REVIEW_SAMPLE_FILES = (
    "01_regular_portal.txt",
    "02_late_portal.txt",
    "03_extension_portal.txt",
)
DEFAULT_ASSESSMENT_DB = Path(
    os.environ.get(
        "ASSESSMENT_DB_PATH",
        str(ROOT / "data" / "assessment.sqlite3"),
    )
)


def _trace_targets(trace_path: Path) -> tuple[dict[str, str], list[str]]:
    """Map assessed sample files to their opaque exported-token prefixes."""
    token_prefixes: dict[str, str] = {}
    assessed_files: list[str] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(" | ", 2)
        if len(parts) != 3 or " " not in parts[0]:
            continue
        _, filename = parts[0].split(" ", 1)
        if parts[1] == "blind_export":
            token_prefixes[filename] = parts[2].split(" | ", 1)[0]
        elif parts[1] == "assess":
            assessed_files.append(filename)
    return token_prefixes, assessed_files


def print_gold_sample_answers(expected_path: Path, sample_dir: Path) -> None:
    """Print the fixed gold labels beside each answer for manual review."""
    expected_criteria = json.loads(
        expected_path.read_text(encoding="utf-8")
    )["expected_criteria"]
    for filename in REVIEW_SAMPLE_FILES:
        answers = split_answer_text(
            (sample_dir / "submissions" / filename).read_text(encoding="utf-8")
        )
        print(f"\n## {filename}")
        for question_no, criteria in expected_criteria[filename].items():
            print(
                f"Q{question_no} gold: "
                f"{json.dumps(criteria, ensure_ascii=False, sort_keys=True)}"
            )
            print(f"Answer: {answers.get(int(question_no), '')}")


def grade_assessor(
    expected_path: Path,
    assessment_db_path: Path,
    trace_path: Path,
) -> int:
    """Report gold agreement and two-pass reliability without setting a threshold."""
    expected_document = json.loads(expected_path.read_text(encoding="utf-8"))
    expected_criteria = expected_document["expected_criteria"]
    token_prefixes, assessed_files = _trace_targets(trace_path)
    if not assessed_files:
        raise ValueError(f"no assess trace lines found in {trace_path}")

    with sqlite3.connect(assessment_db_path) as connection:
        result_rows = connection.execute(
            """
            SELECT token, question_no, criterion_id, verdict, pass1, pass2, reason
            FROM assessment_results
            """
        ).fetchall()
    tokens = {row[0] for row in result_rows}
    rows_by_key = {
        (row[0], row[1], row[2]): (row[3], row[4], row[5], row[6])
        for row in result_rows
    }

    confusion = {gold: Counter() for gold in GOLD_VERDICTS}
    total = unclear = no_evidence = false_met = missing = 0
    disagreements = paired_passes = model_calls = true_met = predicted_met = gold_met = 0
    checked_files = 0
    for filename in assessed_files:
        if filename not in expected_criteria:
            raise ValueError(f"missing gold criteria for assessed file {filename}")
        prefix = token_prefixes.get(filename)
        if prefix is None:
            raise ValueError(f"missing blind-export token for {filename}")
        matching_tokens = [token for token in tokens if token.startswith(prefix)]
        if len(matching_tokens) != 1:
            raise ValueError(
                f"expected one assessment token for {filename}, found "
                f"{len(matching_tokens)}"
            )
        token = matching_tokens[0]
        checked_files += 1
        for question_no, criteria in expected_criteria[filename].items():
            for criterion_id, gold in criteria.items():
                if gold is None:
                    continue
                if gold not in GOLD_VERDICTS:
                    raise ValueError(
                        f"unsupported gold verdict {gold!r} for {criterion_id}"
                    )
                result = rows_by_key.get(
                    (token, int(question_no), criterion_id)
                )
                if result is None:
                    missing += 1
                    continue
                model_verdict, pass1, pass2, _reason = result
                model = (
                    "no_evidence"
                    if model_verdict == "not_met"
                    else model_verdict
                    if model_verdict in RESULT_VERDICTS
                    else "unclear"
                )
                total += 1
                unclear += model == "unclear"
                no_evidence += model == "no_evidence"
                gold_met += gold == "met"
                predicted_met += model == "met"
                true_met += gold == "met" and model == "met"
                false_met += gold == "not_met" and model == "met"
                retry_error = "LLMOutputError" in (_reason or "")
                model_calls += (
                    RETRY_COUNT + 1
                    if pass1 == "invalid" and retry_error
                    else int(pass1 is not None)
                )
                model_calls += (
                    RETRY_COUNT + 1
                    if pass2 == "invalid" and retry_error
                    else int(pass2 is not None)
                )
                confusion[gold][model] += 1
                if pass1 in PASS_VERDICTS and pass2 in PASS_VERDICTS:
                    paired_passes += 1
                    disagreements += pass1 != pass2

    compared = total
    if compared == 0:
        raise ValueError("no gold/model criterion pairs were available to compare")
    print(f"Assessed submissions compared: {checked_files}")
    print("\nConfusion table (gold rows; gold not_met means do not confirm):")
    print("| Gold \\ Result | met | no_evidence | unclear | Total |")
    print("|---|---:|---:|---:|---:|")
    for gold in GOLD_VERDICTS:
        row_total = sum(confusion[gold].values())
        print(
            f"| {gold} | {confusion[gold]['met']} | "
            f"{confusion[gold]['no_evidence']} | {confusion[gold]['unclear']} | "
            f"{row_total} |"
        )

    precision = true_met / predicted_met if predicted_met else None
    recall = true_met / gold_met if gold_met else None
    print(
        "\nPrecision of met: "
        + (f"{true_met}/{predicted_met} ({precision:.1%})" if precision is not None else "n/a")
    )
    print(
        "Recall of met: "
        + (f"{true_met}/{gold_met} ({recall:.1%})" if recall is not None else "n/a")
    )
    print(f"False-met count: {false_met}")
    print(f"No_evidence rate: {no_evidence}/{compared} ({no_evidence / compared:.1%})")
    print(f"Unclear rate: {unclear}/{compared} ({unclear / compared:.1%})")
    print(
        "Pass disagreement rate: "
        f"{disagreements}/{paired_passes} "
        f"({disagreements / paired_passes:.1%})"
        if paired_passes
        else "Pass disagreement rate: no valid paired passes available"
    )
    print(f"Model calls made: {model_calls}")
    print(f"Missing model results: {missing}")
    return 1 if missing else 0


def main() -> int:
    """Run the offline criterion grader against the current trace and DB."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected",
        type=Path,
        default=ROOT / "data" / "sample" / "expected.json",
    )
    parser.add_argument("--assessment-db", type=Path, default=DEFAULT_ASSESSMENT_DB)
    parser.add_argument("--trace", type=Path, default=ROOT / "trace.log")
    parser.add_argument(
        "--review-samples",
        action="store_true",
        help="print gold labels beside answers for submissions 01, 02, and 03",
    )
    arguments = parser.parse_args()
    if arguments.review_samples:
        print_gold_sample_answers(
            arguments.expected,
            ROOT / "data" / "sample",
        )
        return 0
    return grade_assessor(
        arguments.expected,
        arguments.assessment_db,
        arguments.trace,
    )


if __name__ == "__main__":
    raise SystemExit(main())
