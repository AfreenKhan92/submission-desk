"""End-to-end tests for identity scrubbing and blind answer export."""

import csv
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from submission_desk import assessment_store, identity_store
from submission_desk.blind_export import (
    export_to_blind_store,
    split_answer_text,
)
from submission_desk.blind_view import list_assessable
from submission_desk.orchestrator import (
    PipelineItem,
    export_resolved_submission,
    run_pipeline,
)
from submission_desk.matcher import resolve_match
from submission_desk.schemas import Field, Student
from submission_desk.scrubber import build_redaction_terms, scrub
from submission_desk.states import State
from scripts.grade_blind import _matches_raw_value
from scripts.build_cs201_runtime import build as build_cs201_runtime

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
CS201_PACK = ROOT / "data" / "cs201"


def _class_list() -> list[Student]:
    """Load the roster fixture in the same typed form as the intake pipeline."""
    with (SAMPLE_DIR / "class_list.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        return [Student.model_validate(row) for row in csv.DictReader(stream)]


def _run_isolated_pipeline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[list[PipelineItem], dict[str, Path]]:
    """Run all fixtures with separate temporary identity and assessment stores."""
    paths = {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }
    results = run_pipeline(SAMPLE_DIR, assess_limit=0, **paths)
    capsys.readouterr()
    return results, paths


def _item_for(results: list[PipelineItem], filename: str) -> PipelineItem:
    """Find one sample by its original payload filename."""
    return next(
        item
        for item in results
        if item.filename == filename
    )


def test_assessment_database_contains_no_roster_identity_strings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The full exported assessment file contains no class-list identity values."""
    results, paths = _run_isolated_pipeline(tmp_path, capsys)
    assessment_path = paths["assessment_db_path"]
    database_bytes = assessment_path.read_bytes()
    roster = _class_list()

    exported_count = sum(
        item.submission.state == State.READY_TO_ASSESS
        and item.submission.student_id.value is not None
        and item.submission.is_latest is True
        for item in results
    )
    assert exported_count == 10
    assert assessment_store.answer_count(assessment_path) == 40

    identity_strings = {
        value
        for student in roster
        for value in (
            student.name,
            *student.name.split(),
            student.gender,
            student.roll,
            student.email,
        )
        if value
    }
    gender_values = {student.gender for student in roster}
    hits = [
        value
        for value in sorted(identity_strings, key=str.casefold)
        if _matches_raw_value(
            database_bytes,
            value,
            gender=value in gender_values,
        )
    ]
    assert hits == []

    with closing(sqlite3.connect(assessment_path)) as connection:
        answer_texts = [
            row[0]
            for row in connection.execute(
                "SELECT answer_text FROM blind_answers"
            )
        ]
    metadata_values = set()
    for meta_path in (SAMPLE_DIR / "submissions").glob("*.meta.json"):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata_values.add(meta_path.name.removesuffix(".meta.json"))
        for key in (
            "raw_sender_or_email_header",
            "received_at",
            "original_filename",
        ):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                metadata_values.add(value)
    assert all(
        metadata.casefold() not in answer.casefold()
        for metadata in metadata_values
        for answer in answer_texts
    )

    own_name_item = _item_for(results, "10_name_in_answer.txt")
    own_name_student = next(
        student
        for student in roster
        if student.student_id == own_name_item.submission.student_id.value
    )
    own_name_parts = own_name_student.name.split()
    assert all(
        part.casefold().encode("utf-8") not in database_bytes.lower()
        for part in own_name_parts
    )


def test_latest_only_export_refuses_unmatched_and_old_versions_and_is_idempotent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only matched latest records export, and a repeated export reuses its token."""
    results, paths = _run_isolated_pipeline(tmp_path, capsys)
    roster = _class_list()
    before_count = assessment_store.answer_count(paths["assessment_db_path"])
    latest = _item_for(results, "05_aarya_final_v2.txt").submission
    aarya = next(student for student in roster if student.student_id == "S0001")

    first_token = identity_store.blind_export_token(
        latest.submission_id, paths["identity_db_path"]
    )
    assert first_token is not None
    repeated = export_to_blind_store(
        latest,
        aarya,
        roster,
        split_answer_text(latest.extracted_text or ""),
        identity_db_path=paths["identity_db_path"],
        assessment_db_path=paths["assessment_db_path"],
        review_db_path=paths["review_db_path"],
    )
    assert repeated.token == first_token
    assert assessment_store.answer_count(paths["assessment_db_path"]) == before_count

    old_version = _item_for(results, "04_aarya_final.txt").submission
    assert old_version.is_latest is False
    with pytest.raises(ValueError, match="only the latest"):
        export_to_blind_store(
            old_version,
            aarya,
            roster,
            split_answer_text(old_version.extracted_text or ""),
            identity_db_path=paths["identity_db_path"],
            assessment_db_path=paths["assessment_db_path"],
            review_db_path=paths["review_db_path"],
        )

    unmatched = _item_for(results, "12_ambiguous_sender.txt").submission
    assert unmatched.student_id.value is None
    with pytest.raises(ValueError, match="not ready to assess"):
        export_to_blind_store(
            unmatched,
            roster[2],
            roster,
            split_answer_text(unmatched.extracted_text or ""),
            identity_db_path=paths["identity_db_path"],
            assessment_db_path=paths["assessment_db_path"],
            review_db_path=paths["review_db_path"],
        )
    assert assessment_store.answer_count(paths["assessment_db_path"]) == before_count


def test_newer_submission_removes_previously_exported_old_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later arrival retracts the previous version from assessment storage."""
    sample_dir = tmp_path / "sample"
    submissions_dir = sample_dir / "submissions"
    submissions_dir.mkdir(parents=True)
    for filename in (
        "assignment.json",
        "class_list.csv",
        "extensions.json",
        "course_notes.md",
    ):
        shutil.copy2(SAMPLE_DIR / filename, sample_dir / filename)
    for filename in ("04_aarya_final.txt", "04_aarya_final.meta.json"):
        shutil.copy2(SAMPLE_DIR / "submissions" / filename, submissions_dir / filename)
    paths = {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }

    first = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()
    old_submission = first[0].submission
    old_token = identity_store.blind_export_token(
        old_submission.submission_id, paths["identity_db_path"]
    )
    assert old_token is not None
    assert assessment_store.answer_count(paths["assessment_db_path"]) == 4

    for filename in ("05_aarya_final_v2.txt", "05_aarya_final_v2.meta.json"):
        shutil.copy2(SAMPLE_DIR / "submissions" / filename, submissions_dir / filename)
    second = run_pipeline(sample_dir, assess_limit=0, **paths)
    capsys.readouterr()

    assert next(
        item.submission
        for item in second
        if item.filename == "04_aarya_final.txt"
    ).is_latest is False
    assert assessment_store.answers_for_token(
        old_token, paths["assessment_db_path"]
    ) == []
    assert assessment_store.answer_count(paths["assessment_db_path"]) == 4


def test_resolved_cs201_submission_exports_blind_answers_idempotently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime_dir = tmp_path / "cs201-runtime"
    build_cs201_runtime(CS201_PACK, runtime_dir)
    paths = {
        "identity_db_path": tmp_path / "identity.sqlite3",
        "submission_db_path": tmp_path / "submissions.sqlite3",
        "assessment_db_path": tmp_path / "assessment.sqlite3",
        "review_db_path": tmp_path / "review.sqlite3",
        "audit_db_path": tmp_path / "audit.sqlite3",
        "trace_path": tmp_path / "trace.log",
    }
    results = run_pipeline(runtime_dir, assess_limit=0, **paths)
    capsys.readouterr()
    item = next(
        result
        for result in results
        if result.submission.files
        and result.submission.files[0].original_filename
        == "Assgn3_22CSE09.pdf"
    )
    resolved = resolve_match(
        item.submission.submission_id,
        "CSE/22/009",
        "ta-7",
        identity_db_path=paths["identity_db_path"],
        review_db_path=paths["review_db_path"],
        audit_db_path=paths["audit_db_path"],
    )

    first_export = export_resolved_submission(
        item,
        resolved,
        runtime_dir,
        identity_db_path=paths["identity_db_path"],
        assessment_db_path=paths["assessment_db_path"],
        review_db_path=paths["review_db_path"],
    )
    token = identity_store.blind_export_token(
        resolved.submission_id, paths["identity_db_path"]
    )
    assert token == first_export.token
    assert len(assessment_store.answers_for_token(token, paths["assessment_db_path"])) == 4
    first_count = assessment_store.answer_count(paths["assessment_db_path"])

    second_export = export_resolved_submission(
        item,
        resolved,
        runtime_dir,
        identity_db_path=paths["identity_db_path"],
        assessment_db_path=paths["assessment_db_path"],
        review_db_path=paths["review_db_path"],
    )

    assert second_export.token == token
    assert assessment_store.answer_count(paths["assessment_db_path"]) == first_count
    assert len(assessment_store.answers_for_token(token, paths["assessment_db_path"])) == 4


def test_not_answered_and_low_confidence_questions_export_without_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing and low-confidence answers remain explicit and contain no text."""
    results, paths = _run_isolated_pipeline(tmp_path, capsys)
    skipped = _item_for(results, "06_skip_q3.txt").submission
    skipped_token = identity_store.blind_export_token(
        skipped.submission_id, paths["identity_db_path"]
    )
    assert skipped_token is not None
    skipped_rows = {
        answer.question_no: answer
        for answer in assessment_store.answers_for_token(
            skipped_token, paths["assessment_db_path"]
        )
    }
    assert skipped_rows[3].status == "not_answered"
    assert skipped_rows[3].answer_text == ""

    ocr = _item_for(results, "11_photo_ocr.txt").submission
    ocr_token = identity_store.blind_export_token(
        ocr.submission_id, paths["identity_db_path"]
    )
    assert ocr_token is not None
    ocr_rows = assessment_store.answers_for_token(
        ocr_token, paths["assessment_db_path"]
    )
    assert len(ocr_rows) == 4
    assert all(answer.status == "unknown" for answer in ocr_rows)
    assert all(answer.answer_text == "" for answer in ocr_rows)


def test_known_classmate_names_and_signoffs_are_scrubbed() -> None:
    """Known roster names are removed even when they belong to another student."""
    roster = _class_list()
    terms = build_redaction_terms(
        roster[7],
        roster,
        [
            (SAMPLE_DIR / "course_notes.md").read_text(encoding="utf-8"),
            (SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"),
        ],
    )
    classmate_name = roster[11].name
    result = scrub(
        f"I discussed the design with {classmate_name}.\nRegards, Tara\n"
        "Book relation, Copy relation, and SQL are course terms.",
        terms,
    )

    assert classmate_name not in result.text
    assert "[NAME]" in result.text
    assert "Tara" not in result.text
    assert not result.flags
    assert all(
        set(redaction.model_dump()) == {"kind", "original_hash", "position"}
        for redaction in result.redactions
    )
    assert classmate_name not in repr(result.redactions)
    assert "Book relation" in result.text
    assert "Copy relation" in result.text
    assert "SQL" in result.text


def test_known_name_matching_uses_whole_word_boundaries() -> None:
    """A short roster name part does not rewrite a longer unrelated word."""
    student = Student(
        student_id="S-test",
        name="Farhan Ali",
        gender="Non-binary",
        roll="ME/22/058",
        email="farhan.ali@example.invalid",
    )
    result = scrub(
        "normalization remains unchanged; Ali is a standalone name.",
        build_redaction_terms(student, [student]),
    )

    assert result.text == (
        "normalization remains unchanged; [NAME] is a standalone name."
    )


def test_raw_byte_scan_uses_short_and_gender_word_boundaries() -> None:
    """Short roster terms and genders are matched as words, not substrings."""
    assert not _matches_raw_value(b"normalization", "Ali")
    assert _matches_raw_value(b"normalization Ali ", "Ali")
    assert not _matches_raw_value(b"female", "Male", gender=True)
    assert _matches_raw_value(b"prefixFarhan", "Farhan")


def test_unknown_capitalized_name_is_redacted_and_queued_for_ta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unlisted possible names cannot enter the assessor view without review."""
    results, paths = _run_isolated_pipeline(tmp_path, capsys)
    roster = _class_list()
    source = _item_for(results, "01_regular_portal.txt").submission
    student = next(
        person
        for person in roster
        if person.student_id == source.student_id.value
    )
    flagged_submission = source.model_copy(
        update={
            "submission_id": "scrub-unknown-name",
            "state": State.READY_TO_ASSESS,
            "version": 1,
            "is_latest": True,
            "questions_answered": {
                1: Field[bool](
                    value=True,
                    evidence="Q1 heading found",
                    source="test",
                )
            },
        }
    )
    export_result = export_to_blind_store(
        flagged_submission,
        student,
        roster,
        {1: "Q1: I discussed the schema with Zorina Vale."},
        identity_db_path=paths["identity_db_path"],
        assessment_db_path=paths["assessment_db_path"],
        review_db_path=paths["review_db_path"],
        course_materials=[
            (SAMPLE_DIR / "course_notes.md").read_text(encoding="utf-8"),
            (SAMPLE_DIR / "assignment.json").read_text(encoding="utf-8"),
        ],
    )

    assert export_result.flags == ("possible name, TA to check",) * 2
    assert "Zorina" not in assessment_store.answers_for_token(
        export_result.token, paths["assessment_db_path"]
    )[0].answer_text
    assert "Vale" not in assessment_store.answers_for_token(
        export_result.token, paths["assessment_db_path"]
    )[0].answer_text
    assert all(
        answer.token != export_result.token
        for answer in list_assessable(paths["assessment_db_path"])
    )
    with sqlite3.connect(paths["review_db_path"]) as connection:
        row = connection.execute(
            "SELECT kind, reason FROM review_queue WHERE item_id = ?",
            ("scrub-unknown-name:scrub",),
        ).fetchone()
    assert row == (
        "scrub_check",
        "Potential identifying text requires TA scrub review.",
    )


def test_scrubber_catches_roll_email_phone_and_signoff() -> None:
    """Generic identifier patterns are removed even without a roster match."""
    terms = build_redaction_terms(_class_list()[0], _class_list())
    result = scrub(
        "Email someone@outside.example; roll CSE/22/045; phone +1 (555) 234-5678.\n"
        "Submitted by Zorina Vale",
        terms,
    )

    assert "someone@outside.example" not in result.text
    assert "CSE/22/045" not in result.text
    assert "+1 (555) 234-5678" not in result.text
    assert "Zorina Vale" not in result.text
    assert {"email", "roll", "phone", "name"} <= {
        redaction.kind for redaction in result.redactions
    }
    assert result.flags


def test_unknown_single_capitalized_name_is_flagged() -> None:
    """A likely standalone name is not silently left in assessor text."""
    roster = _class_list()
    result = scrub(
        "I discussed the schema with Zorina after class.",
        build_redaction_terms(roster[0], roster),
    )

    assert "Zorina" not in result.text
    assert result.flags == ["possible name, TA to check"]


def test_scrubber_allows_python_keywords_ast_identifiers_and_redacts_comments() -> None:
    """Code identifiers, Node, True, False, None are not flagged; roster names in comments are redacted."""
    roster = _class_list()
    classmate_name = roster[11].name
    terms = build_redaction_terms(roster[0], roster)
    code = (
        "class Node:\n"
        "    def __init__(self, value, next=None):\n"
        "        self.value = value\n"
        "        self.next = next\n\n"
        "def is_ready(flag=True):\n"
        f"    # helper written after talking to {classmate_name}\n"
        "    helper = CustomQueue()\n"
        "    if flag is False:\n"
        "        return None\n"
        "    return helper\n"
    )
    result = scrub(code, terms)

    assert classmate_name not in result.text
    assert "[NAME]" in result.text
    assert "Node" in result.text
    assert "True" in result.text
    assert "False" in result.text
    assert "None" in result.text
    assert "CustomQueue" in result.text
    assert result.flags == []
    assert any(redaction.kind == "name" for redaction in result.redactions)


def test_scrubber_skips_sentence_starts_and_config_terms_but_keeps_mid_sentence_names() -> None:
    """Sentence/list starts and tech terms pass, while mid-sentence names stay flagged/redacted."""
    roster = [
        Student(
            student_id="CSE/22/014",
            name="Meghna Sen",
            gender="",
            roll="CSE/22/014",
            email="meghna.sen22@stu.example.edu",
        )
    ]
    terms = build_redaction_terms(roster[0], roster)
    text = (
        "Choice: arrays are compact. Adding at front is O(n).\n"
        "- Getting by index is O(1).\n"
        "Use Ctrl+Z in Photoshop with Python.\n"
        "I asked Meghna about this, and my friend Zubin helped."
    )
    result = scrub(text, terms)

    for allowed_word in ("Choice", "Adding", "Getting", "Ctrl", "Photoshop", "Python"):
        assert allowed_word in result.text
    assert "Meghna" not in result.text
    assert "[NAME]" in result.text
    assert "Zubin" not in result.text
    assert "[POSSIBLE_NAME]" in result.text
    assert result.flags == ["possible name, TA to check"]
