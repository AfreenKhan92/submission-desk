"""Tests for the deterministic intake, matching, and rule-check workflow."""

import ast
import json
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from submission_desk import (
    blind_export,
    headings,
    identity_store,
    intake,
    review_queue,
    rules,
)
from submission_desk.matcher import (
    Identifiers,
    find_roll_in_header,
    match_student,
    normalize_roll,
    resolve_match,
)
from submission_desk.orchestrator import run_pipeline
from submission_desk.rules import (
    check_on_time,
    compute_lateness,
    count_words,
    detect_questions_answered,
    q1_word_count,
    within_word_limit,
)
from submission_desk.schemas import Assignment, Field, Student
from submission_desk.states import State
from submission_desk.submission_store import submission_count
from scripts.build_cs201_runtime import (
    build as build_cs201_runtime,
    extract_text,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
CS201_PACK = ROOT / "data" / "cs201"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CSE/22/045", ("CSE", "22", "045")),
        ("22cse45", ("CSE", "22", "045")),
        ("cse 22 45", ("CSE", "22", "045")),
        ("CSE-22-045", ("CSE", "22", "045")),
        ("22/CSE/045", ("CSE", "22", "045")),
        ("cse/22/45", ("CSE", "22", "045")),
        ("  CSE / 22 / 045  ", ("CSE", "22", "045")),
        ("22-CSE-45", ("CSE", "22", "045")),
        ("cse22024", ("CSE", "22", "024")),
        ("cse/22/07", ("CSE", "22", "007")),
        ("CSE/22/18", ("CSE", "22", "018")),
        ("not-a-roll", None),
        ("CSE/2022/045", None),
    ],
)
def test_normalize_roll_formats(
    raw: str, expected: tuple[str, str, str] | None
) -> None:
    """Supported roll shapes normalize consistently and malformed input stays unknown."""
    assert normalize_roll(raw) == expected


@pytest.mark.parametrize(
    ("header_text", "expected_roll"),
    [
        ("Rahul Saha 22CSE09", ("CSE", "22", "009")),
        ("Sayan Paul / CSE/22/024", ("CSE", "22", "024")),
        ("Meghna Sen CSE-22-014", ("CSE", "22", "014")),
        ("Rohan Das (22CSE011)", ("CSE", "22", "011")),
        ("Priya Mondal | CSE/22/021 | Sec B", ("CSE", "22", "021")),
        (
            "Name: Aarav Banerjee | Roll: CSE/22/003 | Section A",
            ("CSE", "22", "003"),
        ),
        ("Tanvi Chatterjee — CSE/22/016 — Section B", ("CSE", "22", "016")),
        ("Ankita Dutta, CSE/22/027", ("CSE", "22", "027")),
        ("Sayan Paul cse22024", ("CSE", "22", "024")),
        ("\n\n\n\n\n   Rahul Saha 22CSE09   ", ("CSE", "22", "009")),
        ("# Kunal Ghosh, roll 18, section B\n# CS201 assignment 3", None),
        ("roll 18", None),
    ],
)
def test_find_roll_in_header(
    header_text: str, expected_roll: tuple[str, str, str] | None
) -> None:
    """Header scanner finds real roll tokens in leading lines without guessing."""
    result = find_roll_in_header(header_text)
    if expected_roll is None:
        assert result is None
    else:
        assert result is not None
        assert result[0] == expected_roll
        assert result[1] in header_text


def test_check_on_time_deadline_and_extension_cases() -> None:
    """Deadline comparison is deterministic and unknown receipt time is not guessed."""
    deadline = datetime(2026, 11, 3, 17, 0, tzinfo=timezone.utc)
    before = datetime(2026, 11, 3, 16, 59, tzinfo=timezone.utc)
    after = datetime(2026, 11, 3, 17, 1, tzinfo=timezone.utc)
    extension = datetime(2026, 11, 3, 18, 0, tzinfo=timezone.utc)

    assert check_on_time(before, deadline, None).value is True
    assert check_on_time(after, deadline, None).value is False
    assert check_on_time(after, deadline, extension).value is True
    assert check_on_time(deadline, deadline, None).value is True
    unknown = check_on_time(None, deadline, None)
    assert unknown.value is None
    assert unknown.evidence is None


def test_compute_lateness_bands_and_boundaries() -> None:
    """Lateness bands follow exact second-level deadline and 24h/72h cutoffs."""
    ist = timezone(timedelta(hours=5, minutes=30))
    deadline = datetime(2026, 11, 27, 23, 59, 0, tzinfo=ist)
    ext_mon = datetime(2026, 11, 30, 23, 59, 0, tzinfo=ist)

    on_time = compute_lateness(datetime(2026, 11, 27, 23, 58, 41, tzinfo=ist), deadline, None)
    assert (on_time.band, on_time.penalty_pct, on_time.hours_late) == ("on_time", 0, 0.0)

    exact_deadline = compute_lateness(datetime(2026, 11, 27, 23, 59, 0, tzinfo=ist), deadline, None)
    assert (exact_deadline.band, exact_deadline.penalty_pct) == ("on_time", 0)

    one_sec_late = compute_lateness(datetime(2026, 11, 27, 23, 59, 1, tzinfo=ist), deadline, None)
    assert (one_sec_late.band, one_sec_late.penalty_pct) == ("late_10", 10)

    next_day = compute_lateness(datetime(2026, 11, 28, 2, 40, 9, tzinfo=ist), deadline, None)
    assert (next_day.band, next_day.penalty_pct) == ("late_10", 10)

    exact_24h = compute_lateness(deadline + timedelta(hours=24), deadline, None)
    assert (exact_24h.band, exact_24h.penalty_pct, exact_24h.hours_late) == ("late_10", 10, 24.0)

    over_24h = compute_lateness(deadline + timedelta(hours=24, seconds=1), deadline, None)
    assert (over_24h.band, over_24h.penalty_pct) == ("late_25", 25)

    sun_morning = compute_lateness(datetime(2026, 11, 29, 6, 12, 26, tzinfo=ist), deadline, None)
    assert (sun_morning.band, sun_morning.penalty_pct) == ("late_25", 25)

    with_extension = compute_lateness(datetime(2026, 11, 29, 16, 5, 50, tzinfo=ist), deadline, ext_mon)
    assert (with_extension.band, with_extension.penalty_pct, with_extension.effective_deadline) == (
        "on_time",
        0,
        ext_mon,
    )

    exact_72h = compute_lateness(deadline + timedelta(hours=72), deadline, None)
    assert (exact_72h.band, exact_72h.penalty_pct) == ("late_25", 25)

    over_72h = compute_lateness(deadline + timedelta(hours=73), deadline, None)
    assert (over_72h.band, over_72h.penalty_pct, over_72h.hours_late) == ("not_marked", None, 73.0)

    unknown = compute_lateness(None, deadline, None)
    assert (unknown.band, unknown.penalty_pct, unknown.hours_late) == (None, None, None)
    assert unknown.effective_deadline == deadline


def test_question_detection_handles_skipped_and_unheaded_text() -> None:
    """A missing question is false only when other recognized headings exist."""
    assignment = Assignment.model_validate_json(
        (SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8")
    )
    skipped_text = (
        SAMPLE_DIR / "submissions" / "06_skip_q3.txt"
    ).read_text(encoding="utf-8")
    detected = detect_questions_answered(skipped_text, assignment.questions)
    assert {
        question_no: detected[question_no].value
        for question_no in (1, 2, 3, 4)
    } == {1: True, 2: True, 3: False, 4: True}
    assert "recognized heading line" in (detected[3].evidence or "")

    short_answer = detect_questions_answered("Q1: too short", [1])
    assert short_answer[1].value is False

    unheaded = detect_questions_answered("Plain prose with no question labels.", [1, 2])
    assert all(value.value is None for value in unheaded.values())
    assert all(value.evidence is None for value in unheaded.values())


def test_shared_heading_pattern_supports_real_formats_and_rejects_non_headings() -> None:
    """One shared pattern handles decorated headings and ignores code/math lines."""
    assert rules.HEADING_PATTERN is headings.HEADING_PATTERN
    assert blind_export.ANSWER_HEADING is headings.HEADING_PATTERN

    sample_text = "\n".join(
        [
            "=== Question 1 ===",
            "Arrays give O(1) index lookup while linked lists insert at front in O(1).",
            "# ---------- Question 2 ----------",
            "Q = 3",
            "Time: O(n)",
            "def reverse_list(head): return head",
            "# ---------- Q3 ----------",
            "def is_balanced(s): return True",
            "Q4:",
            "Time complexity is O(n) and space complexity is O(n).",
        ]
    )
    detected = detect_questions_answered(sample_text, [1, 2, 3, 4])
    assert {q: detected[q].value for q in (1, 2, 3, 4)} == {
        1: True,
        2: True,
        3: True,
        4: True,
    }
    split = blind_export.split_answer_text(sample_text)
    assert set(split) == {1, 2, 3, 4}
    assert "Q = 3" in split[2]
    assert "Time: O(n)" in split[2]
    assert "===" not in split[1]
    assert "----------" not in split[2]
    assert "----------" not in split[3]

    plain_heading = headings.HEADING_PATTERN.match("Question 1")
    assert plain_heading is not None
    assert plain_heading.group("q_number") == "1"

    numbered_heading = headings.HEADING_PATTERN.match("1. A relation has attributes.")
    assert numbered_heading is not None
    assert numbered_heading.group("d_number") == "1"
    assert numbered_heading.group("answer") == "A relation has attributes."

    for non_heading in ("Q = 3", "Q1 = 3", "Time: O(n)", "0.5", "print('Q2 tests')"):
        assert headings.HEADING_PATTERN.match(non_heading) is None


def test_word_count_and_limit_are_plain_deterministic_rules() -> None:
    """Word count and limit checks make no model-dependent decisions."""
    assert count_words("one, two and three.") == 4
    assert within_word_limit("one two", 2) is True
    assert within_word_limit("one two three", 2) is False


def _db_paths(tmp_path: Path) -> dict[str, Path]:
    """Provide isolated SQLite paths for pipeline tests."""
    return {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }


def test_pipeline_is_idempotent_routes_ambiguous_match_and_versions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rerun adds no duplicate intake rows and does not auto-link a name."""
    paths = _db_paths(tmp_path)
    first = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()

    ambiguous = next(
        item
        for item in first
        if Path(item.submission.files[0].path).name == "12_ambiguous_sender.txt"
    )
    assert ambiguous.match.status == "ambiguous"
    assert ambiguous.submission.student_id.value is None
    assert ambiguous.submission.state == State.NEEDS_MATCHING
    assert ambiguous.submission.version is None
    assert ambiguous.submission.is_latest is None
    assert {
        candidate.student_id for candidate in ambiguous.match.candidates
    } >= {"S0003", "S0004"}

    version_one = next(
        item
        for item in first
        if Path(item.submission.files[0].path).name == "04_aarya_final.txt"
    )
    version_two = next(
        item
        for item in first
        if Path(item.submission.files[0].path).name == "05_aarya_final_v2.txt"
    )
    assert (version_one.submission.version, version_one.submission.is_latest) == (
        1,
        False,
    )
    assert (version_two.submission.version, version_two.submission.is_latest) == (
        2,
        True,
    )
    assert submission_count(paths["submission_db_path"]) == 12
    first_states = {
        item.submission.submission_id: (
            item.submission.state.value,
            item.submission.student_id.value,
            item.submission.version,
            item.submission.is_latest,
            item.submission.on_time.value,
        )
        for item in first
    }

    second = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()
    assert len(second) == 12
    assert submission_count(paths["submission_db_path"]) == 12
    second_states = {
        item.submission.submission_id: (
            item.submission.state.value,
            item.submission.student_id.value,
            item.submission.version,
            item.submission.is_latest,
            item.submission.on_time.value,
        )
        for item in second
    }
    assert second_states == first_states
    with sqlite3.connect(paths["review_db_path"]) as connection:
        row = connection.execute(
            "SELECT kind FROM review_queue WHERE item_id = ?",
            (ambiguous.submission.submission_id,),
        ).fetchone()
    assert row == ("match",)
    trace_lines = paths["trace_path"].read_text(encoding="utf-8").splitlines()
    assert trace_lines[-1].startswith(
        "ALL - | summary | matched=11, needs_matching=1, stuck=0"
    )
    assert all(
        len(line.split(" | ")) == 4
        and (
            line.split(" | ", maxsplit=1)[0].split(" ", maxsplit=1)[0] == "ALL"
            or len(
                line.split(" | ", maxsplit=1)[0].split(" ", maxsplit=1)[0]
            )
            == 8
        )
        for line in trace_lines
    )
    assert not any("00000000" in line for line in trace_lines)
    ambiguous_trace = next(
        line
        for line in trace_lines
        if "12_ambiguous_sender.txt | matcher |" in line
    )
    assert "identifier='S. Rao'" in ambiguous_trace
    ambiguous_version_trace = next(
        line
        for line in trace_lines
        if "12_ambiguous_sender.txt | version |" in line
    )
    assert "version=None; latest=None" in ambiguous_version_trace
    assert "student not matched, version unknown" in ambiguous_version_trace
    resubmission_version_trace = next(
        line
        for line in trace_lines
        if "05_aarya_final_v2.txt | version |" in line
    )
    assert (
        "ordered by received_at for known matched student"
        in resubmission_version_trace
    )


def test_low_confidence_ocr_keeps_answers_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR below the configured cutoff yields unknown answer flags at intake."""
    monkeypatch.setenv("OCR_CONFIDENCE_THRESHOLD", "0.80")
    submission = intake.ingest(
        SAMPLE_DIR / "submissions" / "11_photo_ocr.meta.json"
    )
    assert submission.low_confidence is True
    assert set(submission.questions_answered) == {1, 2, 3, 4}
    assert all(field.value is None for field in submission.questions_answered.values())


def test_empty_submission_is_stuck_for_human_review_not_unanswered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime_dir = tmp_path / "runtime"
    shutil.copytree(SAMPLE_DIR, runtime_dir)
    payload = runtime_dir / "submissions" / "13_empty.txt"
    payload.write_text("", encoding="utf-8")
    (runtime_dir / "submissions" / "13_empty.txt.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "source_message_id": "empty-submission",
                "received_at": "2026-11-27T18:00:00+05:30",
                "raw_sender_or_email_header": "",
                "original_filename": "empty.txt",
            }
        ),
        encoding="utf-8",
    )
    paths = _db_paths(tmp_path / "db")

    results = run_pipeline(runtime_dir, assess_limit=0, **paths)
    capsys.readouterr()

    empty_item = next(
        item for item in results if item.filename == "13_empty.txt"
    )
    assert empty_item.submission.state == State.STUCK
    assert empty_item.submission.questions_answered == {}
    with sqlite3.connect(paths["review_db_path"]) as connection:
        row = connection.execute(
            "SELECT kind, reason FROM review_queue WHERE item_id = ?",
            (f"{empty_item.submission.submission_id}:stuck",),
        ).fetchone()
    assert row == ("stuck", "ValueError: no extractable text, needs human")


def test_corrupt_pdf_extraction_requests_human_review(tmp_path: Path) -> None:
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"\x00\xffnot a pdf")

    text, note = extract_text(corrupt_pdf)

    assert text == ""
    assert "no extractable text, needs human" in note


def test_image_only_pdf_has_no_extractable_text(tmp_path: Path) -> None:
    from PIL import Image

    image_pdf = tmp_path / "image-only.pdf"
    Image.new("RGB", (2, 2), "white").save(image_pdf, "PDF")

    text, note = extract_text(image_pdf)

    assert text == ""
    assert note == "no extractable text, needs human"


def test_resolve_match_records_human_evidence_and_advances_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A TA resolution is persisted as evidence before moving to assessment."""
    paths = _db_paths(tmp_path)
    results = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()
    ambiguous = next(
        item for item in results if item.match.status == "ambiguous"
    )

    resolved = resolve_match(
        ambiguous.submission.submission_id,
        "S0003",
        "ta-7",
        identity_db_path=paths["identity_db_path"],
        review_db_path=paths["review_db_path"],
        audit_db_path=paths["audit_db_path"],
    )

    assert resolved.state == State.READY_TO_ASSESS
    assert resolved.student_id.value == "S0003"
    assert resolved.student_id.source == "human_review"
    assert resolved.version == 1
    assert resolved.is_latest is True
    assert resolved.on_time.value is True
    assert resolved.on_time.evidence is not None
    with sqlite3.connect(paths["identity_db_path"]) as connection:
        row = connection.execute(
            "SELECT student_id, evidence, resolved_by FROM match_resolutions"
        ).fetchone()
    assert row[0] == "S0003"
    assert "Human match resolution" in row[1]
    assert row[2] == "ta-7"


def test_pipeline_rerun_preserves_human_resolved_match_and_queue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Replaying intake keeps a TA match, its version, state, and queue resolution."""
    paths = _db_paths(tmp_path)
    first = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()
    ambiguous = next(
        item
        for item in first
        if Path(item.submission.files[0].path).name == "12_ambiguous_sender.txt"
    )

    resolved = resolve_match(
        ambiguous.submission.submission_id,
        "S0003",
        "ta-7",
        identity_db_path=paths["identity_db_path"],
        review_db_path=paths["review_db_path"],
        audit_db_path=paths["audit_db_path"],
    )
    with sqlite3.connect(paths["review_db_path"]) as connection:
        before = connection.execute(
            """
            SELECT resolved_by, resolved_at
            FROM review_queue
            WHERE item_id = ? AND kind = 'match'
            """,
            (ambiguous.submission.submission_id,),
        ).fetchone()

    rerun = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()
    preserved = next(
        item
        for item in rerun
        if item.submission.submission_id == ambiguous.submission.submission_id
    )
    with sqlite3.connect(paths["review_db_path"]) as connection:
        after = connection.execute(
            """
            SELECT resolved_by, resolved_at
            FROM review_queue
            WHERE item_id = ? AND kind = 'match'
            """,
            (ambiguous.submission.submission_id,),
        ).fetchone()

    assert before is not None
    assert after == before
    assert preserved.submission.state == State.READY_TO_ASSESS
    assert preserved.submission.student_id.value == "S0003"
    assert preserved.submission.version == resolved.version
    saved = identity_store.get_workflow_submission(
        ambiguous.submission.submission_id,
        paths["identity_db_path"],
    )
    assert saved is not None
    assert saved.state == State.READY_TO_ASSESS
    assert saved.student_id.value == "S0003"
    assert saved.version == resolved.version


def test_late_ambiguous_submission_recomputes_after_human_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resolving fixture 12 recomputes its unknown late status and version."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for file_name in ("assignment.json", "class_list.csv", "extensions.json"):
        shutil.copy2(SAMPLE_DIR / file_name, sample_dir / file_name)
    for file_name in ("12_ambiguous_sender.txt", "12_ambiguous_sender.meta.json"):
        shutil.copy2(SAMPLE_DIR / "submissions" / file_name, submissions_dir)
    meta_path = submissions_dir / "12_ambiguous_sender.meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["received_at"] = "2026-10-16T00:15:00+05:30"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    paths = _db_paths(tmp_path)

    results = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()
    unresolved = results[0].submission
    assert unresolved.state == State.NEEDS_MATCHING
    assert unresolved.version is None
    assert unresolved.is_latest is None
    assert unresolved.on_time.value is None
    assert (
        unresolved.on_time.evidence
        == "student not matched, extension cannot be checked"
    )

    resolved = resolve_match(
        unresolved.submission_id,
        "S0003",
        "ta-7",
        identity_db_path=paths["identity_db_path"],
        review_db_path=paths["review_db_path"],
        audit_db_path=paths["audit_db_path"],
    )

    assert resolved.state == State.READY_TO_ASSESS
    assert resolved.version == 1
    assert resolved.is_latest is True
    assert resolved.on_time.value is False
    assert resolved.on_time.evidence != (
        "student not matched, extension cannot be checked"
    )


def test_cs201_match_resolution_leaves_pending_deadline_undecided(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resolving the emailed student's identity does not decide the disputed deadline."""
    runtime_dir = tmp_path / "cs201-runtime"
    build_cs201_runtime(CS201_PACK, runtime_dir)
    paths = _db_paths(tmp_path)
    results = run_pipeline(runtime_dir, assess_limit=0, **paths)
    capsys.readouterr()
    emailed = next(
        item
        for item in results
        if item.submission.files
        and item.submission.files[0].original_filename
        == "Assgn3_22CSE09.pdf"
    )
    assert review_queue.has_pending_deadline_decision(
        emailed.submission.submission_id,
        paths["review_db_path"],
    )

    resolved = resolve_match(
        emailed.submission.submission_id,
        "CSE/22/009",
        "ta-7",
        identity_db_path=paths["identity_db_path"],
        review_db_path=paths["review_db_path"],
        audit_db_path=paths["audit_db_path"],
    )

    assert resolved.state == State.READY_TO_ASSESS
    assert resolved.student_id.value == "CSE/22/009"
    assert resolved.on_time.value is None
    assert resolved.on_time.evidence == "deadline decision pending (professor)"
    assert review_queue.has_pending_deadline_decision(
        emailed.submission.submission_id,
        paths["review_db_path"],
    )


def test_pipeline_matches_expected_for_all_submissions() -> None:
    """The pytest assertion runs the grader's exact comparisons without exceptions."""
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "grade_intake.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"grade_intake.py exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "Total: 12/12 submissions passed." in completed.stdout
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
    ):
        assert f"| {field_name} |" in completed.stdout


def test_corrupt_metadata_is_parked_in_stuck_without_crashing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One malformed metadata file becomes a stuck queue item, not a run failure."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for file_name in ("assignment.json", "class_list.csv", "extensions.json"):
        shutil.copy2(SAMPLE_DIR / file_name, sample_dir / file_name)
    (submissions_dir / "broken.txt").write_text("Q1: sample text\n", encoding="utf-8")
    (submissions_dir / "broken.meta.json").write_text("{", encoding="utf-8")
    paths = _db_paths(tmp_path)

    results = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()

    assert len(results) == 1
    assert results[0].submission.state == State.STUCK
    assert results[0].submission.stuck_from == State.RECEIVED
    assert results[0].error is not None
    with sqlite3.connect(paths["review_db_path"]) as connection:
        row = connection.execute(
            "SELECT kind, reason FROM review_queue"
        ).fetchone()
    assert row[0] == "stuck"
    assert "JSONDecodeError" in row[1]


def test_run_pipeline_allows_empty_rubric_when_assess_limit_is_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """run_pipeline loads the rubric lazily so assess_limit=0 works with empty rubrics."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for file_name in ("class_list.csv", "extensions.json"):
        shutil.copy2(SAMPLE_DIR / file_name, sample_dir / file_name)
    assignment_doc = json.loads((SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"))
    assignment_doc["rubric"] = {"questions": []}
    (sample_dir / "assignment.json").write_text(
        json.dumps(assignment_doc), encoding="utf-8"
    )
    for file_name in ("01_regular_portal.txt", "01_regular_portal.meta.json"):
        shutil.copy2(SAMPLE_DIR / "submissions" / file_name, submissions_dir)
    paths = _db_paths(tmp_path)

    results = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()

    assert len(results) == 1
    assert results[0].submission.state == State.READY_TO_ASSESS


def test_matching_policy_verified_email_vs_self_declared_header_roll() -> None:
    """Verified emails match; self-declared rolls suggest candidates and flag conflicts."""
    roster = [
        Student(
            student_id="CSE/22/009",
            name="Rahul Saha",
            gender="",
            roll="CSE/22/009",
            email="rahul.saha22@stu.example.edu",
        ),
        Student(
            student_id="CSE/22/016",
            name="Tanvi Chatterjee",
            gender="",
            roll="CSE/22/016",
            email="tanvi.chatterjee22@stu.example.edu",
        ),
        Student(
            student_id="CSE/22/019",
            name="Sneha Biswas",
            gender="",
            roll="CSE/22/019",
            email="sneha.biswas22@stu.example.edu",
        ),
        Student(
            student_id="CSE/22/028",
            name="Tanvi Kar",
            gender="",
            roll="CSE/22/028",
            email="tanvi.kar22@stu.example.edu",
        ),
    ]

    # Non-roster email + self-declared header roll -> ambiguous, roll candidate first
    rahul = match_student(
        Identifiers(
            raw_identifier=Field[str](
                value="rahul.saha.2004@gmail.com",
                evidence="From: Rahul S <rahul.saha.2004@gmail.com>",
                source="sender_header",
            ),
            email=Field[str](
                value="rahul.saha.2004@gmail.com",
                evidence="rahul.saha.2004@gmail.com",
                source="sender_header",
            ),
            header_roll=Field[str](
                value="CSE/22/009",
                evidence="Rahul Saha 22CSE09",
                source="submission_header",
            ),
        ),
        roster,
    )
    assert rahul.status == "ambiguous"
    assert rahul.matched_student_id is None
    assert rahul.candidates[0].student_id == "CSE/22/009"

    # WhatsApp display name + self-declared header roll -> ambiguous, both Tanvis listed
    tanvi = match_student(
        Identifiers(
            raw_identifier=Field[str](
                value="Tanvi",
                evidence="WhatsApp sender: Tanvi",
                source="sender_header",
            ),
            header_roll=Field[str](
                value="CSE/22/016",
                evidence="Tanvi Chatterjee — CSE/22/016 — Section B",
                source="submission_header",
            ),
        ),
        roster,
    )
    assert tanvi.status == "ambiguous"
    assert tanvi.matched_student_id is None
    candidate_ids = [c.student_id for c in tanvi.candidates]
    assert candidate_ids[0] == "CSE/22/016"
    assert "CSE/22/028" in candidate_ids

    # Verified email + conflicting roster header roll -> ambiguous with both candidates
    conflict = match_student(
        Identifiers(
            email=Field[str](
                value="rahul.saha22@stu.example.edu",
                evidence="portal account: rahul.saha22@stu.example.edu",
                source="sender_header",
            ),
            header_roll=Field[str](
                value="CSE/22/016",
                evidence="Tanvi Chatterjee CSE/22/016",
                source="submission_header",
            ),
        ),
        roster,
    )
    assert conflict.status == "ambiguous"
    assert conflict.matched_student_id is None
    assert {c.student_id for c in conflict.candidates} == {
        "CSE/22/009",
        "CSE/22/016",
    }
    assert "conflict" in conflict.evidence.casefold()

    # Verified email + header roll not on roster (typo) -> matches by verified email
    sneha = match_student(
        Identifiers(
            email=Field[str](
                value="sneha.biswas22@stu.example.edu",
                evidence="portal account: sneha.biswas22@stu.example.edu",
                source="sender_header",
            ),
            header_roll=Field[str](
                value="CSE/22/091",
                evidence="Name: Sneha Biswas   Roll: CSE/22/091",
                source="submission_header",
            ),
        ),
        roster,
    )
    assert sneha.status == "matched"
    assert sneha.matched_student_id == "CSE/22/019"


def test_q1_word_limit_counts_only_q1_and_flags_over_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only Q1 counts toward the 200-word limit, recording q1_over_200_words."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for file_name in ("class_list.csv", "extensions.json"):
        shutil.copy2(SAMPLE_DIR / file_name, sample_dir / file_name)
    assignment_doc = json.loads((SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"))
    assignment_doc["word_limit"] = 200
    assignment_doc["rubric"] = {"questions": []}
    (sample_dir / "assignment.json").write_text(
        json.dumps(assignment_doc), encoding="utf-8"
    )

    short_q1 = " ".join(["word"] * 50)
    long_q2 = " ".join(["code"] * 250)
    (submissions_dir / "short_q1.txt").write_text(
        f"Question 1\n{short_q1}\nQuestion 2\n{long_q2}\n", encoding="utf-8"
    )
    (submissions_dir / "short_q1.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-10-15T12:00:00+05:30",
                "raw_sender_or_email_header": "portal account: aarya.sen@example.invalid",
                "original_filename": "short_q1.txt",
            }
        ),
        encoding="utf-8",
    )

    over_q1 = " ".join(["word"] * 205)
    (submissions_dir / "over_q1.txt").write_text(
        f"Question 1\n{over_q1}\nQuestion 2\n{short_q1}\n", encoding="utf-8"
    )
    (submissions_dir / "over_q1.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-10-15T12:05:00+05:30",
                "raw_sender_or_email_header": "portal account: tara.bose@example.invalid",
                "original_filename": "over_q1.txt",
            }
        ),
        encoding="utf-8",
    )

    assert q1_word_count(f"Question 1\n{short_q1}\nQuestion 2\n{long_q2}\n") == 50
    results = run_pipeline(sample_dir, assess_limit=0, **_db_paths(tmp_path))
    capsys.readouterr()
    by_name = {item.filename: item for item in results}

    assert by_name["short_q1.txt"].q1_word_count == 50
    assert by_name["short_q1.txt"].within_word_limit is True
    assert by_name["short_q1.txt"].flags == ()
    assert by_name["over_q1.txt"].q1_word_count == 205
    assert by_name["over_q1.txt"].within_word_limit is False
    assert by_name["over_q1.txt"].flags == ("q1_over_200_words",)
    assert by_name["over_q1.txt"].submission.flags == ["q1_over_200_words"]


def test_image_attachment_marks_absent_questions_unknown_not_false(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing headings stay False normally, but become None with an image attachment."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for file_name in ("class_list.csv", "extensions.json"):
        shutil.copy2(SAMPLE_DIR / file_name, sample_dir / file_name)
    assignment_doc = json.loads((SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"))
    assignment_doc["rubric"] = {"questions": []}
    (sample_dir / "assignment.json").write_text(
        json.dumps(assignment_doc), encoding="utf-8"
    )

    body = (
        "# ---------- Q2 ----------\n"
        "def reverse_list(head): return head\n"
        "# ---------- Q3 ----------\n"
        "def is_balanced(s): return len(s) == 0\n"
    )
    (submissions_dir / "with_jpg.py").write_text(body, encoding="utf-8")
    (submissions_dir / "with_jpg.py.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-10-15T12:00:00+05:30",
                "raw_sender_or_email_header": "portal account: aarya.sen@example.invalid",
                "original_filename": "with_jpg.py",
                "attachments": ["Q1_Q4_handwritten.jpg"],
            }
        ),
        encoding="utf-8",
    )
    (submissions_dir / "no_jpg.py").write_text(body, encoding="utf-8")
    (submissions_dir / "no_jpg.py.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-10-15T12:05:00+05:30",
                "raw_sender_or_email_header": "portal account: tara.bose@example.invalid",
                "original_filename": "no_jpg.py",
                "attachments": [],
            }
        ),
        encoding="utf-8",
    )

    results = run_pipeline(sample_dir, assess_limit=0, **_db_paths(tmp_path))
    capsys.readouterr()
    by_name = {item.filename: item for item in results}

    with_jpg_q = by_name["with_jpg.py"].submission.questions_answered
    assert {q: with_jpg_q[q].value for q in (1, 2, 3, 4)} == {
        1: None,
        2: True,
        3: True,
        4: None,
    }
    assert "handwritten attachment" in (with_jpg_q[1].evidence or "")

    no_jpg_q = by_name["no_jpg.py"].submission.questions_answered
    assert {q: no_jpg_q[q].value for q in (1, 2, 3, 4)} == {
        1: False,
        2: True,
        3: True,
        4: False,
    }


def test_disputed_channels_unverified_email_and_resubmission_queue_deadline_decisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Disputed channels/senders stay on_time=None and queue deadline_decision items."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    shutil.copy2(SAMPLE_DIR / "extensions.json", sample_dir / "extensions.json")
    assignment_doc = json.loads((SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"))
    assignment_doc["deadline"] = "2026-11-27T23:59:00+05:30"
    assignment_doc["rubric"] = {"questions": []}
    (sample_dir / "assignment.json").write_text(
        json.dumps(assignment_doc), encoding="utf-8"
    )
    (sample_dir / "course_notes.md").write_text(
        "1.3 WhatsApp, Google Drive links and other channels are **not** accepted submission channels.\n",
        encoding="utf-8",
    )
    (sample_dir / "class_list.csv").write_text(
        "student_id,name,gender,roll,email\n"
        "S1,Portal User,,CSE/22/001,portal.user@stu.example.edu\n"
        "S2,Resub User,,CSE/22/002,resub.user@stu.example.edu\n"
        "S3,Email User,,CSE/22/003,email.user@stu.example.edu\n",
        encoding="utf-8",
    )

    # Portal upload in the hour before deadline
    (submissions_dir / "portal_ok.txt").write_text("Q1: valid portal upload text.", encoding="utf-8")
    (submissions_dir / "portal_ok.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-11-27T23:30:00+05:30",
                "raw_sender_or_email_header": "portal account: portal.user@stu.example.edu",
                "original_filename": "portal_ok.txt",
            }
        ),
        encoding="utf-8",
    )
    # Unverified email claiming portal outage
    (submissions_dir / "outage_email.txt").write_text(
        "Assignment 3 (sent by email, portal was down)\nQ1: answer text.",
        encoding="utf-8",
    )
    (submissions_dir / "outage_email.meta.json").write_text(
        json.dumps(
            {
                "source": "email",
                "received_at": "2026-11-27T23:41:00+05:30",
                "raw_sender_or_email_header": "From: Student <student@gmail.com>",
                "original_filename": "outage_email.txt",
            }
        ),
        encoding="utf-8",
    )
    # WhatsApp channel not accepted by Rule 1.3
    (submissions_dir / "wa.txt").write_text("Q1: whatsapp submission text.", encoding="utf-8")
    (submissions_dir / "wa.meta.json").write_text(
        json.dumps(
            {
                "source": "whatsapp",
                "received_at": "2026-11-27T22:47:00+05:30",
                "raw_sender_or_email_header": "WhatsApp sender: Student",
                "original_filename": "wa.txt",
            }
        ),
        encoding="utf-8",
    )
    # Resubmission: on-time v1 superseded by 10% late v2
    (submissions_dir / "resub_v1.txt").write_text("Q1: first version answer.", encoding="utf-8")
    (submissions_dir / "resub_v1.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-11-27T20:00:00+05:30",
                "raw_sender_or_email_header": "portal account: resub.user@stu.example.edu",
                "original_filename": "resub_v1.txt",
            }
        ),
        encoding="utf-8",
    )
    (submissions_dir / "resub_v2.txt").write_text("Q1: corrected version answer.", encoding="utf-8")
    (submissions_dir / "resub_v2.meta.json").write_text(
        json.dumps(
            {
                "source": "portal",
                "received_at": "2026-11-28T02:40:00+05:30",
                "raw_sender_or_email_header": "portal account: resub.user@stu.example.edu",
                "original_filename": "resub_v2.txt",
            }
        ),
        encoding="utf-8",
    )

    paths = _db_paths(tmp_path)
    results = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()
    by_name = {item.filename: item for item in results}

    outage_item = by_name["outage_email.txt"]
    assert outage_item.submission.on_time.value is None
    assert outage_item.lateness is None
    assert "unverified_sender" in outage_item.flags
    assert "portal_log_conflicts_with_outage_claim" in outage_item.flags

    wa_item = by_name["wa.txt"]
    assert wa_item.submission.on_time.value is None
    assert wa_item.lateness is None
    assert "channel_not_accepted" in wa_item.flags

    resub_v2 = by_name["resub_v2.txt"]
    assert resub_v2.submission.is_latest is True
    assert resub_v2.submission.on_time.value is False
    assert resub_v2.lateness is not None and resub_v2.lateness.penalty_pct == 10

    trace_lines = paths["trace_path"].read_text(encoding="utf-8").splitlines()
    assert any(
        "outage_email.txt | rules | on_time=unknown (needs human decision)" in line
        for line in trace_lines
    )
    assert any(
        "wa.txt | rules | on_time=unknown (needs human decision)" in line
        for line in trace_lines
    )

    with sqlite3.connect(paths["review_db_path"]) as connection:
        deadline_rows = connection.execute(
            "SELECT item_id, reason, resolved_at FROM review_queue WHERE kind = 'deadline_decision'"
        ).fetchall()
    assert len(deadline_rows) == 3
    assert all(row[2] is None for row in deadline_rows)
    assert any("rule 2.4" in row[1] and "v2, 10% late" in row[1] for row in deadline_rows)


def test_tightened_match_candidates_rules_and_cap() -> None:
    """Self-declared matching uses strict token matches, cap=3, and excludes auto-matched."""
    roster = [
        Student(student_id="CSE/22/009", name="Rahul Saha", gender="", roll="CSE/22/009", email="r@stu.edu"),
        Student(student_id="CSE/22/010", name="Farhan Ali", gender="", roll="CSE/22/010", email="f@stu.edu"),
        Student(student_id="CSE/22/015", name="Imran Hossain", gender="", roll="CSE/22/015", email="i@stu.edu"),
        Student(student_id="CSE/22/016", name="Tanvi Chatterjee", gender="", roll="CSE/22/016", email="tc@stu.edu"),
        Student(student_id="CSE/22/022", name="Manish Yadav", gender="", roll="CSE/22/022", email="m@stu.edu"),
        Student(student_id="CSE/22/026", name="Pritam Kundu", gender="", roll="CSE/22/026", email="p@stu.edu"),
        Student(student_id="CSE/22/028", name="Tanvi Kar", gender="", roll="CSE/22/028", email="tk@stu.edu"),
        Student(student_id="CSE/22/031", name="Tanvi Sen", gender="", roll="CSE/22/031", email="ts@stu.edu"),
        Student(student_id="CSE/22/032", name="Tanvi Roy", gender="", roll="CSE/22/032", email="tr@stu.edu"),
    ]

    tanvi = match_student(
        Identifiers(
            raw_identifier=Field[str](value="Tanvi", evidence="WhatsApp sender: Tanvi", source="sender_header"),
            header_roll=Field[str](value="CSE/22/016", evidence="Tanvi Chatterjee CSE/22/016", source="submission_header"),
        ),
        roster,
        excluded_name_student_ids={"CSE/22/031", "CSE/22/032"},
    )
    assert [c.student_id for c in tanvi.candidates] == ["CSE/22/016", "CSE/22/028"]
    for unwanted in ("CSE/22/010", "CSE/22/015", "CSE/22/022", "CSE/22/026"):
        assert unwanted not in [c.student_id for c in tanvi.candidates]

    # Capped at 3 even if 4 match
    capped = match_student(
        Identifiers(
            raw_identifier=Field[str](value="Tanvi", evidence="WhatsApp sender: Tanvi", source="sender_header"),
        ),
        roster,
    )
    assert len(capped.candidates) == 3

    # Excluded auto-matched student still appears if matched by header_roll
    header_override = match_student(
        Identifiers(
            raw_identifier=Field[str](value="Tanvi", evidence="WhatsApp sender: Tanvi", source="sender_header"),
            header_roll=Field[str](value="CSE/22/031", evidence="Tanvi Sen CSE/22/031", source="submission_header"),
        ),
        roster,
        excluded_name_student_ids={"CSE/22/031"},
    )
    assert header_override.candidates[0].student_id == "CSE/22/031"
    assert len(header_override.candidates) == 3
    assert set(c.student_id for c in header_override.candidates) == {
        "CSE/22/031",
        "CSE/22/028",
        "CSE/22/032",
    }


def test_pipeline_modules_never_reference_expected_json() -> None:
    """Runtime intake, matching, rules, and orchestration avoid grading truth."""
    module_dir = ROOT / "src" / "submission_desk"
    for module_name in ("intake.py", "matcher.py", "rules.py", "orchestrator.py"):
        source = (module_dir / module_name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        expected_paths = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "expected.json" in node.value
        ]
        assert expected_paths == []
