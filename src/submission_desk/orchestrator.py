"""Run intake, matching, and deterministic rules without aborting on one bad item."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from submission_desk import (
    assessment_store,
    identity_store,
    review_queue,
    submission_store,
)
from submission_desk.assessor import assess_token
from submission_desk.blind_export import (
    BlindExportResult,
    export_to_blind_store,
    split_answer_text,
)
from submission_desk.intake import ingest, submission_path_for_meta
from submission_desk.matcher import (
    Identifiers,
    MatchResult,
    assign_versions,
    match_student,
)
from submission_desk.rules import (
    LatenessResult,
    accepted_channels_from_notes,
    check_disputed_deadline,
    check_on_time,
    compute_lateness,
    detect_questions_answered,
    has_image_attachment,
    q1_word_count,
)
from submission_desk.schemas import Assignment, Field, Student, Submission
from submission_desk.rubric import load_rubric
from submission_desk.states import State, transition


@dataclass
class PipelineItem:
    """In-memory result for grading and human-readable workflow tracing."""

    submission: Submission
    match: MatchResult
    word_count: int | None
    within_word_limit: bool | None
    error: str | None = None
    filename: str | None = None
    lateness: LatenessResult | None = None
    q1_word_count: int | None = None
    flags: tuple[str, ...] = ()


def _collect_portal_upload_times(meta_paths: list[Path]) -> list[datetime]:
    """Collect known portal upload timestamps across the batch without guessing."""
    timestamps: list[datetime] = []
    for meta_path in meta_paths:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict) or meta.get("source") != "portal":
            continue
        raw_received = meta.get("received_at")
        if not isinstance(raw_received, str) or not raw_received.strip():
            continue
        try:
            timestamps.append(datetime.fromisoformat(raw_received))
        except ValueError:
            continue
    return timestamps


def _read_assignment(sample_dir: Path) -> Assignment:
    """Load the assignment instructions used by deterministic rule checks."""
    return Assignment.model_validate_json(
        (sample_dir / "assignment.json").read_text(encoding="utf-8")
    )


def export_resolved_submission(
    item: PipelineItem,
    resolved_submission: Submission,
    runtime_dir: Path,
    *,
    identity_db_path: Path | None = None,
    assessment_db_path: Path | None = None,
    review_db_path: Path | None = None,
) -> BlindExportResult:
    """Apply a saved match to one in-memory intake item and export it immediately."""
    if item.submission.submission_id != resolved_submission.submission_id:
        raise ValueError("resolved submission does not match the intake item")
    submission = item.submission.model_copy(
        update={
            "student_id": resolved_submission.student_id,
            "on_time": resolved_submission.on_time,
            "extension_until": resolved_submission.extension_until,
            "version": resolved_submission.version,
            "is_latest": resolved_submission.is_latest,
            "state": resolved_submission.state,
            "stuck_from": resolved_submission.stuck_from,
        }
    )
    item.submission = submission
    if (
        submission.state != State.READY_TO_ASSESS
        or submission.student_id.value is None
        or submission.is_latest is not True
    ):
        raise ValueError("submission must be matched, latest, and ready to assess")
    if submission.extracted_text is None:
        raise ValueError("submission has no extracted text to export")

    class_list = _read_class_list(runtime_dir, identity_db_path)
    student = next(
        (
            roster_student
            for roster_student in class_list
            if roster_student.student_id == submission.student_id.value
        ),
        None,
    )
    if student is None:
        raise ValueError("matched student is missing from the class list")

    assignment = _read_assignment(runtime_dir)
    course_materials = [assignment.model_dump_json()]
    notes_path = runtime_dir / "course_notes.md"
    if notes_path.is_file():
        course_materials.append(notes_path.read_text(encoding="utf-8"))
    return export_to_blind_store(
        submission,
        student,
        class_list,
        split_answer_text(submission.extracted_text),
        identity_db_path=identity_db_path,
        assessment_db_path=assessment_db_path,
        review_db_path=review_db_path,
        course_materials=course_materials,
    )


def _read_class_list(
    sample_dir: Path, identity_db_path: Path | None
) -> list[Student]:
    """Load the roster and keep the identity-side copy up to date."""
    roster_path = sample_dir / "class_list.csv"
    with roster_path.open(encoding="utf-8", newline="") as stream:
        students = [Student.model_validate(row) for row in csv.DictReader(stream)]
    for student in students:
        identity_store.upsert_student(student, identity_db_path)
    return students


def _read_extensions(sample_dir: Path) -> dict[str, Field[datetime]]:
    """Read approved extension dates without inferring extensions from messages."""
    document = json.loads(
        (sample_dir / "extensions.json").read_text(encoding="utf-8")
    )
    extensions: dict[str, Field[datetime]] = {}
    for note in document["notes"]:
        raw_until = note["extension_until"]
        student_id = note["student_id"]
        extensions[student_id] = Field[datetime](
            value=datetime.fromisoformat(raw_until),
            evidence=(
                f"TA extension note for {student_id}: extension_until {raw_until}"
            ),
            source="extensions.json",
        )
    return extensions


def _trace_line(
    submission_id: str,
    filename: str,
    step: str,
    result: str,
    evidence: str,
) -> str:
    """Keep trace records on one line even when metadata contains line breaks."""
    safe_evidence = " ".join(evidence.split())
    safe_filename = " ".join(filename.split()).replace("|", "_")
    return (
        f"{submission_id[:8]} {safe_filename} | {step} | {result} "
        f"| evidence: {safe_evidence}"
    )


def _format_weight(weight: float) -> str:
    """Render confirmed rubric weights without implying a final mark."""
    return f"{weight:.2f}".rstrip("0").rstrip(".")


def _fallback_submission(meta_path: Path) -> tuple[Submission, list[str], str]:
    """Create a stable unknown-identity record for malformed intake metadata."""
    try:
        payload_path = submission_path_for_meta(meta_path)
    except (FileNotFoundError, ValueError):
        payload_path = meta_path
    payload = payload_path.read_bytes() if payload_path.is_file() else b""
    meta = meta_path.read_bytes() if meta_path.is_file() else b""
    hashes = [
        hashlib.sha256(payload).hexdigest(),
        hashlib.sha256(meta).hexdigest(),
    ]
    source_message_id = f"{meta_path.name}:{hashes[1]}"
    submission_id = submission_store.make_submission_id(
        "unknown", source_message_id, hashes
    )
    submission = Submission(
        submission_id=submission_id,
        student_id=Field[str](value=None),
        received_at=Field[datetime](value=None, source="missing_or_corrupt_meta"),
        files=[],
        questions_answered={},
        version=None,
        is_latest=None,
        on_time=Field[bool](value=None),
        extension_until=None,
        state=State.RECEIVED,
        source_message_id=source_message_id,
    )
    return submission, hashes, source_message_id


def _register_submission(
    submission: Submission,
    submission_db_path: Path | None,
    identity_db_path: Path | None,
    fallback_hashes: list[str] | None = None,
    fallback_message_id: str | None = None,
    *,
    persist_workflow: bool = True,
) -> None:
    """Upsert the stable intake fingerprint before any downstream processing."""
    if submission.source is not None and submission.source.value is not None:
        source = submission.source.value
        message_id = submission.source_message_id or submission.submission_id
        hashes = [file_ref.sha256 for file_ref in submission.files]
    else:
        source = "unknown"
        message_id = fallback_message_id or submission.source_message_id
        if message_id is None:
            raise ValueError("submission has no stable source message identifier")
        hashes = fallback_hashes or []
    stored_id = submission_store.upsert_submission(
        source, message_id, hashes, submission_db_path
    )
    if stored_id != submission.submission_id:
        raise ValueError("submission ID does not match its intake fingerprint")
    if persist_workflow:
        identity_store.save_workflow_snapshot(submission, identity_db_path)


def _restore_workflow_fields(
    submission: Submission,
    saved: Submission,
) -> None:
    """Keep persisted decisions while refreshing the current intake payload."""
    submission.student_id = saved.student_id
    submission.received_at = saved.received_at
    submission.version = saved.version
    submission.is_latest = saved.is_latest
    submission.on_time = saved.on_time
    submission.extension_until = saved.extension_until
    submission.assignment_deadline = saved.assignment_deadline
    submission.state = saved.state
    submission.stuck_from = saved.stuck_from


def _stuck_result(
    submission: Submission,
    match_result: MatchResult,
    error: Exception,
    step: str,
    identity_db_path: Path | None,
    review_db_path: Path | None,
    submission_db_path: Path | None,
    audit_db_path: Path | None,
    filename: str,
    trace_lines: list[str],
    fallback_hashes: list[str] | None = None,
    fallback_message_id: str | None = None,
    *,
    preserve_workflow: bool = False,
) -> PipelineItem:
    """Isolate an item-level failure, persist it as stuck, and queue human review."""
    reason = f"{type(error).__name__}: {error}"
    if not preserve_workflow:
        try:
            _register_submission(
                submission,
                submission_db_path,
                identity_db_path,
                fallback_hashes,
                fallback_message_id,
            )
            if submission.state != State.STUCK:
                transition(
                    submission,
                    State.STUCK,
                    actor="system",
                    reason=reason,
                    audit_db_path=audit_db_path,
                )
            review_queue.add_item(
                f"{submission.submission_id}:stuck",
                "stuck",
                reason,
                review_db_path,
            )
            identity_store.save_workflow_snapshot(submission, identity_db_path)
        except Exception as recovery_error:
            reason = (
                f"{reason}; stuck handling failed: "
                f"{type(recovery_error).__name__}: {recovery_error}"
            )
    trace_lines.append(
        _trace_line(
            submission.submission_id,
            filename,
            step,
            "preserved workflow; step failed" if preserve_workflow else "failed",
            reason,
        )
    )
    trace_lines.append(
        _trace_line(
            submission.submission_id,
            filename,
            "state",
            submission.state.value if preserve_workflow else State.STUCK.value,
            "human workflow preserved"
            if preserve_workflow
            else "system review required",
        )
    )
    return PipelineItem(
        submission=submission,
        match=match_result,
        word_count=None,
        within_word_limit=None,
        error=reason,
        filename=filename,
    )


def run_pipeline(
    sample_dir: Path,
    *,
    identity_db_path: Path | None = None,
    submission_db_path: Path | None = None,
    assessment_db_path: Path | None = None,
    review_db_path: Path | None = None,
    audit_db_path: Path | None = None,
    trace_path: Path | None = None,
    assess_limit: int | None = None,
) -> list[PipelineItem]:
    """Run intake, matching, blind export, and optional bounded draft assessment."""
    sample_dir = Path(sample_dir)
    if assess_limit is not None and assess_limit < 0:
        raise ValueError("assess_limit must be zero or a positive integer")
    assignment = _read_assignment(sample_dir)
    class_list = _read_class_list(sample_dir, identity_db_path)
    extensions = _read_extensions(sample_dir)
    identity_store.replace_extension_grants(extensions, identity_db_path)
    submissions_dir = sample_dir / "submissions"
    meta_paths = sorted(submissions_dir.glob("*.meta.json"))
    course_notes_path = sample_dir / "course_notes.md"
    course_notes_text = (
        course_notes_path.read_text(encoding="utf-8")
        if course_notes_path.is_file()
        else None
    )
    accepted_channels = accepted_channels_from_notes(course_notes_text)
    portal_upload_times = _collect_portal_upload_times(meta_paths)
    roster_emails = {
        student.email.strip().casefold()
        for student in class_list
        if student.email.strip()
    }
    trace_lines: list[str] = []
    results: list[PipelineItem] = []

    existing_matched_ids = {
        saved.student_id.value
        for saved in identity_store.list_workflow_submissions(identity_db_path)
        if saved.student_id.value is not None
    }
    preserved_workflow_ids: set[str] = set()
    preserved_versions: dict[str, tuple[int | None, bool | None]] = {}
    ingested_entries: list[
        tuple[
            Path,
            Submission | None,
            str,
            Identifiers | None,
            MatchResult | None,
            bool,
        ]
    ] = []
    batch_auto_matched_ids: set[str] = set()

    for meta_path in meta_paths:
        filename = meta_path.name.removesuffix(".meta.json")
        try:
            submission = ingest(meta_path)
            filename = Path(submission.files[0].path).name
            submission.assignment_deadline = assignment.deadline
            saved = identity_store.get_workflow_submission(
                submission.submission_id, identity_db_path
            )
            resolution = identity_store.get_match_resolution(
                submission.submission_id, identity_db_path
            )
            preserve = resolution is not None or (
                saved is not None
                and saved.state
                in {State.DRAFT_READY, State.APPROVED, State.FEEDBACK_SENT}
            )
            if preserve:
                if saved is not None:
                    _restore_workflow_fields(submission, saved)
                    preserved_versions[submission.submission_id] = (
                        saved.version,
                        saved.is_latest,
                    )
                if resolution is not None:
                    resolved_student_id, resolution_evidence = resolution
                    submission.student_id = Field[str](
                        value=resolved_student_id,
                        evidence=resolution_evidence,
                        source="human_review",
                    )
                    if submission.state == State.NEEDS_MATCHING:
                        submission.state = State.READY_TO_ASSESS
                    initial_match = MatchResult(
                        status="matched",
                        candidates=[],
                        matched_student_id=resolved_student_id,
                        method="none",
                        evidence=resolution_evidence,
                    )
                elif submission.student_id.value is not None:
                    initial_match = MatchResult(
                        status="matched",
                        candidates=[],
                        matched_student_id=submission.student_id.value,
                        method="none",
                        evidence=(
                            submission.student_id.evidence
                            or "preserved persisted workflow decision"
                        ),
                    )
                else:
                    initial_match = MatchResult(
                        status="unknown",
                        candidates=[],
                        method="none",
                        evidence="preserved persisted workflow decision",
                    )
                preserved_workflow_ids.add(submission.submission_id)
            else:
                initial_match = None
            _register_submission(
                submission,
                submission_db_path,
                identity_db_path,
                persist_workflow=not preserve or saved is None,
            )
            identifiers = Identifiers(
                raw_identifier=submission.raw_identifier,
                email=submission.email,
                header_roll=submission.header_roll,
            )
            if initial_match is None:
                initial_match = match_student(identifiers, class_list)
            if (
                initial_match.status == "matched"
                and initial_match.matched_student_id is not None
            ):
                batch_auto_matched_ids.add(initial_match.matched_student_id)
            ingested_entries.append(
                (
                    meta_path,
                    submission,
                    filename,
                    identifiers,
                    initial_match,
                    preserve,
                )
            )
        except Exception as error:
            fallback_submission, fallback_hashes, fallback_message_id = (
                _fallback_submission(meta_path)
            )
            try:
                filename = submission_path_for_meta(meta_path).name
            except (FileNotFoundError, ValueError):
                filename = meta_path.name
            fallback_submission.assignment_deadline = assignment.deadline
            results.append(
                _stuck_result(
                    fallback_submission,
                    MatchResult(
                        status="unknown",
                        candidates=[],
                        method="none",
                        evidence="Matching was not reached.",
                    ),
                    error,
                    "intake",
                    identity_db_path,
                    review_db_path,
                    submission_db_path,
                    audit_db_path,
                    filename,
                    trace_lines,
                    fallback_hashes,
                    fallback_message_id,
                )
            )

    auto_matched_ids = existing_matched_ids | batch_auto_matched_ids

    for (
        meta_path,
        submission,
        filename,
        identifiers,
        initial_match,
        preserve,
    ) in ingested_entries:
        assert submission is not None
        assert identifiers is not None
        assert initial_match is not None
        current_step = "intake"
        fallback_hashes: list[str] | None = None
        fallback_message_id: str | None = None
        match_result = initial_match
        try:
            trace_lines.append(
                _trace_line(
                    submission.submission_id,
                    Path(submission.files[0].path).name,
                    "intake",
                    submission.state.value,
                    (
                        f"source={submission.source.value if submission.source else 'unknown'}; "
                        f"received_at={submission.received_at.evidence or 'unknown'}; "
                        f"sha256={submission.files[0].sha256}"
                    ),
                )
            )

            current_step = "matcher"
            if not preserve and initial_match.status != "matched":
                match_result = match_student(
                    identifiers,
                    class_list,
                    excluded_name_student_ids=auto_matched_ids,
                )
            if preserve:
                target_state = submission.state
                state_reason = match_result.evidence
            else:
                if match_result.status == "matched":
                    student_id = match_result.matched_student_id
                    if student_id is None:
                        raise ValueError("matched result has no student_id")
                    submission.student_id = Field[str](
                        value=student_id,
                        evidence=match_result.evidence,
                        source=f"exact_{match_result.method}",
                    )
                    submission.extension_until = extensions.get(student_id)
                    target_state = State.READY_TO_ASSESS
                    state_reason = f"Exact {match_result.method} identity match."
                else:
                    target_state = State.NEEDS_MATCHING
                    state_reason = match_result.evidence
                    review_queue.add_item(
                        submission.submission_id,
                        "match",
                        match_result.evidence,
                        review_db_path,
                    )
                transition(
                    submission,
                    target_state,
                    actor="system",
                    reason=state_reason,
                    audit_db_path=audit_db_path,
                )
                _register_submission(
                    submission, submission_db_path, identity_db_path
                )
            candidates_evidence = "; ".join(
                f"{candidate.student_id}={candidate.score:.3f}"
                for candidate in match_result.candidates
            )
            identifier_field = (
                identifiers.email
                if match_result.method == "email"
                else identifiers.raw_identifier
                or identifiers.header_roll
                or identifiers.email
            )
            identifier_value = (
                identifier_field.value if identifier_field is not None else None
            )
            match_evidence = (
                f"identifier={identifier_value!r}; {match_result.evidence}"
            )
            trace_lines.append(
                _trace_line(
                    submission.submission_id,
                    Path(submission.files[0].path).name,
                    "matcher",
                    f"{match_result.status} -> {target_state.value}",
                    f"{match_evidence}; candidates={candidates_evidence or 'none'}",
                )
            )

            current_step = "rules"
            if submission.extracted_text is None:
                raise ValueError("intake did not produce submission text")
            if not submission.extracted_text.strip():
                raise ValueError("no extractable text, needs human")
            received_at = submission.received_at.value
            extension_until_value = (
                submission.extension_until.value
                if submission.extension_until is not None
                else None
            )
            channel = (
                submission.source.value
                if submission.source is not None and submission.source.value is not None
                else "unknown"
            )
            sender_email = (
                submission.email.value if submission.email is not None else None
            )
            verified_sender = bool(
                sender_email and sender_email.strip().casefold() in roster_emails
            )
            dispute_flags, dispute_reasons = check_disputed_deadline(
                channel=channel,
                received_at=received_at,
                deadline=assignment.deadline,
                sender_email=sender_email,
                verified_sender=verified_sender,
                submission_text=submission.extracted_text,
                portal_upload_times=portal_upload_times,
                accepted_channels=accepted_channels,
            )
            disputed_deadline = bool(
                {"channel_not_accepted", "unverified_sender"} & set(dispute_flags)
            )
            if disputed_deadline:
                dispute_evidence = "; ".join(dispute_reasons)
                submission.on_time = Field[bool](
                    value=None,
                    evidence=dispute_evidence,
                    source="rule_check",
                )
                lateness: LatenessResult | None = None
                review_queue.add_item(
                    f"{submission.submission_id}:deadline",
                    "deadline_decision",
                    dispute_evidence,
                    review_db_path,
                )
            elif (
                submission.student_id.value is None
                and received_at is not None
                and received_at > assignment.deadline
            ):
                submission.on_time = Field[bool](
                    value=None,
                    evidence="student not matched, extension cannot be checked",
                    source="rule_check",
                )
                lateness = None
            else:
                submission.on_time = check_on_time(
                    received_at,
                    assignment.deadline,
                    extension_until_value,
                )
                lateness = compute_lateness(
                    received_at,
                    assignment.deadline,
                    extension_until_value,
                )
            if submission.low_confidence:
                submission.questions_answered = {
                    question.question_no: Field[bool](
                        value=None, source="low_confidence_ocr"
                    )
                    for question in assignment.questions
                }
            else:
                submission.questions_answered = detect_questions_answered(
                    submission.extracted_text,
                    assignment.questions,
                    has_image_attachment=has_image_attachment(
                        submission.attachments
                    ),
                )
            word_count = q1_word_count(submission.extracted_text)
            q1_state = submission.questions_answered.get(1)
            if word_count is not None:
                within_limit: bool | None = word_count <= assignment.word_limit
            elif q1_state is not None and q1_state.value is None:
                within_limit = None
            else:
                within_limit = True
            rule_flags: list[str] = list(dispute_flags)
            if word_count is not None and word_count > assignment.word_limit:
                rule_flags.append("q1_over_200_words")
            submission.flags = list(rule_flags)
            questions_evidence = ", ".join(
                f"Q{question_no}="
                f"{field.value if field.value is not None else 'unknown'}"
                for question_no, field in sorted(
                    submission.questions_answered.items()
                )
            )
            on_time_evidence = (
                lateness.evidence
                if lateness is not None
                else (submission.on_time.evidence or "received_at unknown")
            )
            penalty_label = (
                "unknown"
                if lateness is None or lateness.band is None
                else (
                    "not_marked"
                    if lateness.band == "not_marked"
                    else f"{lateness.penalty_pct}%"
                )
            )
            on_time_trace = (
                "unknown (needs human decision)"
                if disputed_deadline
                else str(submission.on_time.value)
            )
            rules_evidence = (
                f"{on_time_evidence}; "
                f"q1_word_count={word_count}/{assignment.word_limit}; "
                f"flags={','.join(rule_flags) or 'none'}; "
                f"question headings checked={questions_evidence}; "
                f"low_confidence={submission.low_confidence}"
            )
            _register_submission(
                submission, submission_db_path, identity_db_path
            )
            trace_lines.append(
                _trace_line(
                    submission.submission_id,
                    Path(submission.files[0].path).name,
                    "rules",
                    (
                        f"on_time={on_time_trace}; "
                        f"penalty={penalty_label}; "
                        f"within_word_limit={within_limit}"
                    ),
                    rules_evidence,
                )
            )
            results.append(
                PipelineItem(
                    submission=submission,
                    match=match_result,
                    word_count=word_count,
                    within_word_limit=within_limit,
                    filename=Path(submission.files[0].path).name,
                    lateness=lateness,
                    q1_word_count=word_count,
                    flags=tuple(rule_flags),
                )
            )
        except Exception as error:
            if submission is None:
                submission, fallback_hashes, fallback_message_id = (
                    _fallback_submission(meta_path)
                )
                try:
                    filename = submission_path_for_meta(meta_path).name
                except (FileNotFoundError, ValueError):
                    filename = meta_path.name
                submission.assignment_deadline = assignment.deadline
            if submission.submission_id in preserved_workflow_ids:
                reason = f"{type(error).__name__}: {error}"
                trace_lines.append(
                    _trace_line(
                        submission.submission_id,
                        filename,
                        current_step,
                        "preserved workflow; step failed",
                        reason,
                    )
                )
                results.append(
                    PipelineItem(
                        submission=submission,
                        match=match_result,
                        word_count=None,
                        within_word_limit=None,
                        error=reason,
                        filename=filename,
                    )
                )
            else:
                results.append(
                    _stuck_result(
                        submission,
                        match_result,
                        error,
                        current_step,
                        identity_db_path,
                        review_db_path,
                        submission_db_path,
                        audit_db_path,
                        filename,
                        trace_lines,
                        fallback_hashes,
                        fallback_message_id,
                    )
                )

    all_submissions = {
        submission.submission_id: submission
        for submission in identity_store.list_workflow_submissions(identity_db_path)
    }
    all_submissions.update(
        {result.submission.submission_id: result.submission for result in results}
    )
    assign_versions(list(all_submissions.values()))
    for submission_id, (version, is_latest) in preserved_versions.items():
        if submission_id in all_submissions:
            all_submissions[submission_id].version = version
            all_submissions[submission_id].is_latest = is_latest
    for submission in all_submissions.values():
        identity_store.save_workflow_snapshot(submission, identity_db_path)

    results_by_id = {result.submission.submission_id: result for result in results}
    by_student: dict[str, list[Submission]] = {}
    for submission in all_submissions.values():
        if submission.student_id.value is not None:
            by_student.setdefault(submission.student_id.value, []).append(
                submission
            )
    for student_subs in by_student.values():
        if len(student_subs) < 2:
            continue
        latest_sub = next(
            (sub for sub in student_subs if sub.is_latest is True), None
        )
        earlier_on_time = [
            sub
            for sub in student_subs
            if sub.is_latest is False and sub.on_time.value is True
        ]
        if (
            latest_sub is not None
            and latest_sub.on_time.value is False
            and earlier_on_time
        ):
            latest_item = results_by_id.get(latest_sub.submission_id)
            penalty_pct = (
                latest_item.lateness.penalty_pct
                if latest_item is not None and latest_item.lateness is not None
                else None
            )
            penalty_desc = (
                f"{penalty_pct}% late" if penalty_pct is not None else "late"
            )
            earlier_v = earlier_on_time[0].version
            latest_ts = (
                latest_sub.received_at.evidence
                or (
                    latest_sub.received_at.value.isoformat()
                    if latest_sub.received_at.value is not None
                    else "unknown"
                )
            )
            latest_ch = (
                latest_sub.source.value
                if latest_sub.source is not None
                else "unknown"
            )
            review_queue.add_item(
                f"{latest_sub.submission_id}:deadline",
                "deadline_decision",
                (
                    f"latest version (v{latest_sub.version}, {penalty_desc}) "
                    f"supersedes on-time v{earlier_v} per rule 2.4, professor to "
                    f"confirm (channel={latest_ch}, received={latest_ts})"
                ),
                review_db_path,
            )

    course_materials = [assignment.model_dump_json()]
    if course_notes_text is not None:
        course_materials.append(course_notes_text)
    exported_tokens: list[tuple[int, str]] = []
    for result_index, result in enumerate(results):
        version_evidence = (
            "student not matched, version unknown"
            if (
                result.submission.version is None
                and result.submission.is_latest is None
            )
            else "ordered by received_at for known matched student"
        )
        trace_lines.append(
            _trace_line(
                result.submission.submission_id,
                result.filename or "unknown",
                "version",
                (
                    f"version={result.submission.version}; "
                    f"latest={result.submission.is_latest}"
                ),
                version_evidence,
            )
        )
        submission = result.submission
        if (
            submission.student_id.value is not None
            and submission.is_latest is False
        ):
            try:
                token = identity_store.blind_export_token(
                    submission.submission_id, identity_db_path
                )
                if token is not None:
                    assessment_store.delete_token(token, assessment_db_path)
            except Exception as error:
                results[result_index] = _stuck_result(
                    submission,
                    result.match,
                    error,
                    "blind_export_cleanup",
                    identity_db_path,
                    review_db_path,
                    submission_db_path,
                    audit_db_path,
                    result.filename or "unknown",
                    trace_lines,
                    preserve_workflow=(
                        submission.submission_id in preserved_workflow_ids
                    ),
                )
            continue
        if (
            submission.state != State.READY_TO_ASSESS
            or submission.student_id.value is None
            or submission.is_latest is not True
        ):
            continue
        current_student = next(
            (
                student
                for student in class_list
                if student.student_id == submission.student_id.value
            ),
            None,
        )
        try:
            if current_student is None:
                raise ValueError("matched student is missing from the class list")
            if submission.extracted_text is None:
                raise ValueError("submission has no extracted text to export")
            export_result = export_to_blind_store(
                submission,
                current_student,
                class_list,
                split_answer_text(submission.extracted_text),
                identity_db_path=identity_db_path,
                assessment_db_path=assessment_db_path,
                review_db_path=review_db_path,
                course_materials=course_materials,
            )
        except Exception as error:
            results[result_index] = _stuck_result(
                submission,
                result.match,
                error,
                "blind_export",
                identity_db_path,
                review_db_path,
                submission_db_path,
                audit_db_path,
                result.filename or "unknown",
                trace_lines,
                preserve_workflow=(
                    submission.submission_id in preserved_workflow_ids
                ),
            )
            continue
        redaction_summary = ", ".join(
            f"{kind}={count}"
            for kind, count in export_result.redaction_counts.items()
        ) or "none"
        trace_lines.append(
            _trace_line(
                submission.submission_id,
                result.filename or "unknown",
                "blind_export",
                export_result.token[:6],
                f"redactions={redaction_summary}; flags={len(export_result.flags)}",
            )
        )
        exported_tokens.append((result_index, export_result.token))

    tokens_to_assess = (
        exported_tokens
        if assess_limit is None
        else exported_tokens[:assess_limit]
    )
    rubric = load_rubric(sample_dir / "assignment.json") if tokens_to_assess else None
    for result_index, token in tokens_to_assess:
        assert rubric is not None
        result = results[result_index]
        submission = result.submission
        question_results = assess_token(
            token,
            rubric,
            assessment_db_path=assessment_db_path,
        )
        by_question = {
            question.question_no: question for question in question_results
        }
        rendered_questions = []
        evidence_parts = []
        for question in rubric.questions:
            assessment = by_question[question.question_no]
            criteria_for_review = [
                criterion
                for criterion in assessment.criteria
                if criterion.status in {"professor_to_check", "professor_to_judge"}
            ]
            if criteria_for_review:
                for criterion in criteria_for_review:
                    reason = criterion.reason or (
                        f"professor to judge: {criterion.criterion_id}"
                        if criterion.status == "professor_to_judge"
                        else "criterion requires professor review"
                    )
                    review_queue.add_item(
                        (
                            f"{submission.submission_id}:assessment:"
                            f"Q{question.question_no}:{criterion.criterion_id}"
                        ),
                        "assessment_check",
                        reason,
                        review_db_path,
                    )
            if assessment.status == "professor_to_check" and (
                not criteria_for_review
                or assessment.evidence.startswith(
                    "no criteria confirmed on an answered question"
                )
            ):
                review_queue.add_item(
                    (
                        f"{submission.submission_id}:assessment:"
                        f"Q{question.question_no}"
                    ),
                    "assessment_check",
                    assessment.evidence,
                    review_db_path,
                )
            if assessment.status == "professor_to_check":
                rendered_questions.append(
                    f"Q{question.question_no}=professor_to_check "
                    f"(confirmed {_format_weight(assessment.confirmed_points)}/"
                    f"{_format_weight(assessment.available_points)} weight; "
                    f"open: {', '.join(assessment.open_criteria)})"
                )
                evidence_parts.append(
                    f"Q{question.question_no}: {assessment.evidence}"
                )
            elif assessment.status == "rule_checked":
                if assessment.rule_check_score is None:
                    raise ValueError("rule-checked questions must include their result")
                rendered_questions.append(
                    f"Q{question.question_no}="
                    f"{_format_weight(assessment.rule_check_score)} "
                    "(not answered; rule check)"
                )
                evidence_parts.append(
                    f"Q{question.question_no}: {assessment.evidence}"
                )
            else:
                rendered_questions.append(
                    f"Q{question.question_no}=confirmed "
                    f"{_format_weight(assessment.confirmed_points)}/"
                    f"{_format_weight(assessment.available_points)} weight; "
                    f"open: {', '.join(assessment.open_criteria) or 'none'}"
                )
                evidence_parts.append(
                    f"Q{question.question_no}: {assessment.evidence}"
                )
        all_questions_ready = (
            len(by_question) == len(rubric.questions)
            and all(
                by_question[question.question_no].status
                in {"draft", "professor_to_check", "rule_checked"}
                for question in rubric.questions
            )
        )
        if (
            all_questions_ready
            and submission.state == State.READY_TO_ASSESS
            and submission.submission_id not in preserved_workflow_ids
        ):
            transition(
                submission,
                State.DRAFT_READY,
                actor="system",
                reason=(
                    "Every rubric question has a score or an explicit "
                    "professor review flag."
                ),
                audit_db_path=audit_db_path,
            )
            identity_store.save_workflow_snapshot(submission, identity_db_path)
        trace_lines.append(
            _trace_line(
                submission.submission_id,
                result.filename or "unknown",
                "assess",
                " ".join(rendered_questions),
                "; ".join(part for part in evidence_parts if part),
            )
        )

    matched_count = sum(
        result.submission.student_id.value is not None for result in results
    )
    needs_matching_count = sum(
        result.submission.state == State.NEEDS_MATCHING for result in results
    )
    stuck_count = sum(
        result.submission.state == State.STUCK for result in results
    )
    trace_lines.append(
        "ALL - | summary | "
        f"matched={matched_count}, needs_matching={needs_matching_count}, "
        f"stuck={stuck_count} | evidence: totals for {len(results)} submissions"
    )

    output_trace = trace_path or Path.cwd() / "trace.log"
    output_trace.parent.mkdir(parents=True, exist_ok=True)
    output_trace.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    for line in trace_lines:
        print(line)
    return results
