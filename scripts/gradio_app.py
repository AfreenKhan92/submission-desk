"""Gradio front end for the CS201 Submission Desk.

Run from the repo root:   python scripts/gradio_app.py
Needs `pip install gradio`. Ollama is only needed for triage, help-desk answers and draft marking;
everything else (queue, matching, lateness, similarity, trace, audit) is plain code and works without it.

Design notes
- Everything calls the repo's own functions. No business rule is re-implemented here.
- "Build and run" RESETS all databases (the pipeline re-registers every submission as freshly received,
  which would otherwise overwrite a TA's match decision). Run it once per session, then review.
- The marking tab shows an anonymous token by default; names are only revealed on request.
"""

from __future__ import annotations

import contextlib
import csv
import html
import io
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import gradio as gr

from scripts.approve import (
    DEFAULT_DB_DIR,
    apply_decision,
    list_drafts,
    run_cs201_draft_assessment,
)
from scripts.build_cs201_runtime import build as build_runtime
from submission_desk import identity_store, llm_client
from submission_desk import feedback
from submission_desk.help_agent import answer_question, number_course_notes, run_help_desk
from submission_desk.matcher import resolve_match
from submission_desk.orchestrator import (
    PipelineItem,
    export_resolved_submission,
    run_pipeline,
)
from submission_desk.similarity import detect_similarity_from_items
from submission_desk.states import State
from submission_desk.triage_agent import confirm_extension, triage_messages

PACK = ROOT / "data" / "cs201"
RUNTIME = ROOT / "data" / "runtime" / "cs201"
DB = DEFAULT_DB_DIR
ID_DB, SUB_DB, ASS_DB = DB / "identity.sqlite3", DB / "submissions.sqlite3", DB / "assessment.sqlite3"
REV_DB, AUD_DB, CACHE_DB = DB / "review.sqlite3", DB / "audit.sqlite3", DB / "llm_cache.sqlite3"
UI_DB = DB / "ui_decisions.sqlite3"


class Desk:
    """In-memory result of the last pipeline run (needed for filenames, candidates, lateness)."""

    results: list[PipelineItem] | None = None


DESK = Desk()


# ------------------------------------------------------------------ helpers
def ollama_status() -> str:
    model = llm_client.DEFAULT_MODEL
    try:
        tags = httpx.get("http://localhost:11434/api/tags", timeout=2.0).json()
        names = [m.get("name", "") for m in tags.get("models", [])]
        if any(n.split(":")[0] == model.split(":")[0] and n == model for n in names) or model in names:
            return f"**Ollama: running**, model `{model}` available."
        return f"**Ollama: running**, but model `{model}` is not pulled (`ollama pull {model}`)."
    except Exception:
        return (
            "**Ollama: not reachable.** Queue, matching, lateness, similarity and the audit trail still work. "
            "Triage, help answers and draft marking need it and will route to a human instead."
        )


def _sql(db: Path, query: str, params: tuple = ()) -> list[tuple]:
    if not db.is_file():
        return []
    try:
        with closing(sqlite3.connect(db)) as connection:
            return connection.execute(query, params).fetchall()
    except sqlite3.OperationalError:  # table not created yet (for example before triage has run)
        return []


def _need_run() -> str | None:
    return None if DESK.results else "Run the pipeline first (top of the page)."


def _roster() -> list[dict]:
    path = RUNTIME / "class_list.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _roster_choices() -> list[str]:
    return [f"{r['roll']} | {r['name']} (Sec {r.get('section', '?')})" for r in _roster()]


def _roll_from_choice(choice: str | None) -> str | None:
    return choice.split(" | ")[0].strip() if choice else None


def _original(item: PipelineItem) -> str:
    if item.submission.files:
        return item.submission.files[0].original_filename
    return item.filename or item.submission.source_message_id or item.submission.submission_id


def _snapshot(item: PipelineItem):
    return identity_store.get_workflow_submission(item.submission.submission_id, ID_DB) or item.submission


def _answered(sub) -> str:
    marks = {True: "yes", False: "NO", None: "?"}
    return " ".join(
        f"Q{n}:{marks[sub.questions_answered[n].value]}" for n in sorted(sub.questions_answered)
    )


# --------------------------------------------------------------- pipeline
def build_and_run() -> tuple[str, pd.DataFrame, pd.DataFrame, str]:
    """Reset everything, rebuild the runtime folder from the official pack, run the pipeline."""
    try:
        build_runtime(PACK, RUNTIME)  # also removes RUNTIME/db: a clean slate by design
        DB.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            DESK.results = run_pipeline(
                RUNTIME,
                assess_limit=0,
                identity_db_path=ID_DB,
                submission_db_path=SUB_DB,
                assessment_db_path=ASS_DB,
                review_db_path=REV_DB,
                audit_db_path=AUD_DB,
                trace_path=DB / "trace.log",
            )
    except Exception as error:  # surface it, never crash the UI silently
        DESK.results = None
        return f"Pipeline failed: `{type(error).__name__}: {error}`", pd.DataFrame(), pd.DataFrame(), ""
    queue, missing, summary = overview()
    return f"Pipeline ran on {len(DESK.results)} submissions. Databases were reset.", queue, missing, summary


def overview() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not DESK.results:
        return pd.DataFrame(), pd.DataFrame(), "No run yet."
    rows, matched = [], set()
    disputed = {
        r[0].split(":")[0]
        for r in _sql(REV_DB, "SELECT item_id FROM review_queue WHERE kind='deadline_decision' AND resolved_at IS NULL")
    }
    for item in DESK.results:
        snap = _snapshot(item)
        student = snap.student_id.value
        if student:
            matched.add(student)
        late = item.lateness.penalty_pct if item.lateness else None
        on_time = snap.on_time.value
        rows.append(
            {
                "File": _original(item),
                "Channel": item.submission.source.value if item.submission.source else "?",
                "Student": student or "UNMATCHED",
                "Ver": snap.version if snap.version is not None else "-",
                "Latest": {True: "yes", False: "no", None: "-"}[snap.is_latest],
                "On time": (
                    "DISPUTED (professor)"
                    if item.submission.submission_id in disputed
                    else {True: "yes", False: "NO", None: "UNKNOWN"}[on_time]
                ),
                "Late %": "-" if late is None else late,
                "Answered": _answered(item.submission),
                "State": snap.state.value,
                "Flags": ", ".join(item.flags) or "-",
            }
        )
    queue = pd.DataFrame(rows)
    missing = pd.DataFrame(
        [{"Roll": r["roll"], "Name": r["name"], "Section": r.get("section", "")} for r in _roster() if r["roll"] not in matched]
    )
    counts = queue["State"].value_counts().to_dict()
    summary = " | ".join(f"**{k}**: {v}" for k, v in sorted(counts.items()))
    summary += f"\n\n{len(missing)} of {len(_roster())} roster students have no matched submission."
    return queue, missing, summary


def review_queue_table(only_open: bool) -> pd.DataFrame:
    rows = _sql(REV_DB, "SELECT kind, item_id, reason, created_at, resolved_by, resolved_at FROM review_queue ORDER BY kind, created_at")
    frame = pd.DataFrame(rows, columns=["Kind", "Item", "Reason", "Created", "Resolved by", "Resolved at"])
    if only_open and not frame.empty:
        frame = frame[frame["Resolved at"].isna()]
    return frame


# ---------------------------------------------------------------- matching
def _open_match_items() -> dict[str, PipelineItem]:
    open_ids = {r[0] for r in _sql(REV_DB, "SELECT item_id FROM review_queue WHERE kind='match' AND resolved_at IS NULL")}
    return {i.submission.submission_id: i for i in (DESK.results or []) if i.submission.submission_id in open_ids}


def match_choices() -> list[str]:
    return [f"{_original(i)}  [{sid[:8]}]" for sid, i in _open_match_items().items()]


def match_details(choice: str | None):
    if not choice:
        return "Pick an unmatched submission.", gr.update(choices=_roster_choices(), value=None)
    sid_prefix = choice.rsplit("[", 1)[1].rstrip("]")
    item = next((i for sid, i in _open_match_items().items() if sid.startswith(sid_prefix)), None)
    if item is None:
        return "Already resolved.", gr.update()
    lines = [
        f"**{_original(item)}** via **{item.submission.source.value if item.submission.source else '?'}**",
        f"Why it needs a human: {item.match.evidence}",
        f"Flags: {', '.join(item.flags) or 'none'}",
        "",
        "Candidates (suggestions only, never an automatic match):",
    ]
    lines += [f"- `{c.student_id}` score {c.score:.2f}: {c.evidence}" for c in item.match.candidates] or ["- none"]
    first = item.match.candidates[0].student_id if item.match.candidates else None
    options = _roster_choices()
    default = next((o for o in options if first and o.startswith(first)), None)
    return "\n".join(lines), gr.update(choices=options, value=default)


def confirm_match(choice: str | None, student_choice: str | None, reviewer: str):
    if not choice or not student_choice:
        return "Choose both a submission and a student.", gr.update(choices=match_choices())
    sid_prefix = choice.rsplit("[", 1)[1].rstrip("]")
    item = next((i for sid, i in _open_match_items().items() if sid.startswith(sid_prefix)), None)
    if item is None:
        return "That item is no longer open.", gr.update(choices=match_choices())
    try:
        out = resolve_match(
            item.submission.submission_id,
            _roll_from_choice(student_choice),
            reviewer or "ta",
            identity_db_path=ID_DB,
            review_db_path=REV_DB,
            audit_db_path=AUD_DB,
        )
    except Exception as error:
        return f"Could not resolve: `{type(error).__name__}: {error}`", gr.update(choices=match_choices())
    try:
        export_resolved_submission(
            item,
            out,
            RUNTIME,
            identity_db_path=ID_DB,
            assessment_db_path=ASS_DB,
            review_db_path=REV_DB,
        )
    except Exception as error:
        return (
            f"Match saved, but blind export failed: `{type(error).__name__}: {error}`",
            gr.update(choices=match_choices(), value=None),
        )
    note = (
        f"Matched to `{out.student_id.value}`; state is now `{out.state.value}`, "
        f"version {out.version}; blind answers exported. "
        "This records WHO the student is. Whether the submission counts as on time is a separate "
        "deadline decision (see the Deadlines tab)."
    )
    return note, gr.update(choices=match_choices(), value=None)


# --------------------------------------------------------------- deadlines
def _ui_connect() -> sqlite3.Connection:
    DB.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(UI_DB)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS deadline_decisions (
            item_id TEXT PRIMARY KEY, decision TEXT NOT NULL, note TEXT,
            decided_by TEXT NOT NULL, decided_at TEXT NOT NULL)"""
    )
    return connection


def deadline_choices() -> list[str]:
    rows = _sql(REV_DB, "SELECT item_id, reason FROM review_queue WHERE kind='deadline_decision' AND resolved_at IS NULL")
    by_id = {i.submission.submission_id: i for i in (DESK.results or [])}
    out = []
    for item_id, _reason in rows:
        base = item_id.split(":")[0]
        item = by_id.get(base)
        out.append(f"{_original(item) if item else item_id}  [{item_id}]")
    return out


def deadline_details(choice: str | None) -> str:
    if not choice:
        return "Pick an item."
    item_id = choice.rsplit("[", 1)[1].rstrip("]")
    rows = _sql(REV_DB, "SELECT reason FROM review_queue WHERE item_id=?", (item_id,))
    base = item_id.split(":")[0]
    item = next((i for i in (DESK.results or []) if i.submission.submission_id == base), None)
    text = [f"**Evidence the system has:** {rows[0][0] if rows else 'n/a'}"]
    if item and item.lateness:
        text.append(f"**Lateness calculation:** {item.lateness.evidence}")
    if item:
        text.append(f"**Flags:** {', '.join(item.flags) or 'none'}")
    return "\n\n".join(text)


def record_deadline(choice: str | None, decision: str, note: str, reviewer: str):
    if not choice:
        return "Pick an item.", gr.update()
    item_id = choice.rsplit("[", 1)[1].rstrip("]")
    with closing(_ui_connect()) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO deadline_decisions VALUES (?,?,?,?,?)",
            (item_id, decision, note, reviewer or "professor", datetime.now(timezone.utc).isoformat()),
        )
    with closing(sqlite3.connect(REV_DB)) as connection, connection:
        connection.execute(
            "UPDATE review_queue SET resolved_by=?, resolved_at=? WHERE item_id=? AND resolved_at IS NULL",
            (reviewer or "professor", datetime.now(timezone.utc).isoformat(), item_id),
        )
    return f"Recorded: **{decision}**. (Stored for the professor's marks sheet; it does not change the automatic lateness figure.)", gr.update(choices=deadline_choices(), value=None)


def deadline_log() -> pd.DataFrame:
    rows = _sql(UI_DB, "SELECT item_id, decision, note, decided_by, decided_at FROM deadline_decisions")
    return pd.DataFrame(rows, columns=["Item", "Decision", "Note", "By", "At"])


# ------------------------------------------------------------------ triage
def run_triage():
    messages = RUNTIME / "messages.json"
    if not messages.is_file():
        return "messages.json not found. Build and run the pipeline first.", pd.DataFrame(), gr.update()
    try:
        results = triage_messages(
            messages, cache_db_path=CACHE_DB, review_db_path=REV_DB, audit_db_path=AUD_DB, identity_db_path=ID_DB
        )
    except Exception as error:
        return f"Triage failed: `{type(error).__name__}: {error}`", pd.DataFrame(), gr.update()
    rows = []
    for r in results:
        value = r.step.value
        rows.append(
            {
                "Message": r.message_id,
                "Category": r.effective_category or (value.category if value else None),
                "Student (as written)": value.student_name_as_written if value else None,
                "Until": r.parsed_until.isoformat() if r.parsed_until else (value.until_text if value else None),
                "Quote verified": r.quote_ok,
                "Confidence": f"{value.confidence:.2f}" if value else "-",
                "Status": r.step.status,
            }
        )
    return f"Triaged {len(results)} messages.", pd.DataFrame(rows), gr.update(choices=pending_choices())


def pending_choices() -> list[str]:
    rows = _sql(
        ID_DB,
        "SELECT item_id, message_id, student_name, extension_until FROM pending_extensions WHERE confirmed_at IS NULL",
    )
    return [f"{m} | {n or 'unnamed'} | until {u} [{i}]" for i, m, n, u in rows]


def confirm_pending(choice: str | None, student_choice: str | None, reviewer: str):
    if not choice:
        return "Nothing selected.", gr.update()
    item_id = choice.rsplit("[", 1)[1].rstrip("]")
    try:
        field = confirm_extension(
            item_id,
            reviewer or "ta",
            student_id=_roll_from_choice(student_choice),
            identity_db_path=ID_DB,
            review_db_path=REV_DB,
            audit_db_path=AUD_DB,
        )
    except Exception as error:
        return f"Could not confirm: `{type(error).__name__}: {error}`", gr.update(choices=pending_choices())
    return f"Extension confirmed until {field.value.isoformat() if field.value else '?'}.", gr.update(choices=pending_choices(), value=None)


# -------------------------------------------------------------------- help
def _numbered() -> dict[int, str]:
    return number_course_notes(RUNTIME / "course_notes.md")


def ask_help(question: str):
    if not question.strip():
        return "Type a question.", ""
    if not (RUNTIME / "course_notes.md").is_file():
        return "Build and run the pipeline first.", ""
    numbered = _numbered()
    try:
        out = answer_question(
            "UI", question.strip(), numbered, cache_db_path=CACHE_DB, review_db_path=REV_DB, audit_db_path=AUD_DB
        )
    except Exception as error:
        return f"Help agent failed: `{type(error).__name__}: {error}`. A human (TA) should answer this.", ""
    cited = "\n".join(f"- line {n}: {numbered.get(n, '(missing)')}" for n in out.cited_lines) or "- none"
    banner = {"answered": "Answered from the course notes", "TA": "Passed to the TA", "declined": "Declined (rule)"}[out.route]
    return f"**{banner}**\n\n{out.answer_or_route}", f"Cited lines:\n{cited}"


def run_all_help() -> pd.DataFrame:
    if not (RUNTIME / "course_notes.md").is_file():
        return pd.DataFrame()
    try:
        outcomes = run_help_desk(
            RUNTIME / "course_notes.md",
            PACK / "student_questions.csv",
            cache_db_path=CACHE_DB,
            review_db_path=REV_DB,
            audit_db_path=AUD_DB,
        )
    except Exception as error:
        return pd.DataFrame([{"Error": f"{type(error).__name__}: {error}"}])
    return pd.DataFrame(
        [
            {
                "ID": o.question_id,
                "Question": o.question,
                "Route": o.route,
                "Answer / route": o.answer_or_route,
                "Cited lines": ", ".join(map(str, o.cited_lines)) or "-",
            }
            for o in outcomes
        ]
    )


# ------------------------------------------------------------------- marks
def generate_drafts(all_students: bool):
    if (msg := _need_run()):
        return msg, gr.update()
    ids = tuple(
        sorted({i.submission.student_id.value for i in DESK.results if i.submission.student_id.value and i.submission.is_latest})
    )
    try:
        kwargs = {"target_student_ids": ids} if all_students else {}
        run_cs201_draft_assessment(RUNTIME, DB, pipeline_results=DESK.results, **kwargs)
    except Exception as error:
        return f"Drafting failed: `{type(error).__name__}: {error}`", gr.update()
    drafts = list_drafts(DB)
    questions = [q for d in drafts for q in d["questions"]]
    check = sum(q.status == "professor_to_check" for q in questions)
    message = f"Drafts created for {len(drafts)} students. **{check} of {len(questions)} questions need your check.**"
    class_summary = feedback.get_class_summary(ASS_DB)
    if class_summary:
        message += "\n\n**Class summary (counted facts):**\n" + "\n".join(
            f"- {line}" for line in class_summary
        )
    if questions and all("OllamaUnavailableError" in (q.reason or "") for q in questions):
        message = (
            "The model was not reachable, so **no marks were produced** (every question is marked professor to check). "
            "Start Ollama and generate again, or enter marks yourself with edit-mark."
        )
    return message, gr.update(choices=draft_choices(False))


def draft_choices(reveal: bool) -> list[str]:
    out = []
    for d in list_drafts(DB):
        who = f"{d['student_id']} {d['student_name']}" if reveal else f"token {d['token'][:8]}"
        out.append(f"{who} | final {d['final_marks']} | {d['state']} [{d['submission_id'][:12]}]")
    return out


def _find_draft(choice: str | None) -> dict | None:
    if not choice:
        return None
    prefix = choice.rsplit("[", 1)[1].rstrip("]")
    return next((d for d in list_drafts(DB) if d["submission_id"].startswith(prefix)), None)


def draft_details(choice: str | None, reveal: bool):
    d = _find_draft(choice)
    if d is None:
        return "Pick a draft.", pd.DataFrame()
    head = (
        f"**{d['student_id']} {d['student_name']}**" if reveal else f"**Anonymous token {d['token'][:8]}**"
    )
    head += (
        f"\n\nRaw marks **{d['raw_marks']}**, Q1 length penalty **{d['q1_penalty']}**, "
        f"late penalty **{d['late_penalty_pct']}%**, draft total **{d['final_marks']}**. "
        f"State: `{d['state']}`. Decision so far: `{d['decision']}`."
    )
    if d["feedback_lines"]:
        head += "\n\n**Feedback preview (draft only):**\n" + "\n".join(
            f"- {line}" for line in d["feedback_lines"]
        )
    else:
        head += "\n\n**Feedback preview:** not generated."
    frame = pd.DataFrame(
        [
            {
                "Q": q.question_no,
                "Band": q.band,
                "Suggested marks": q.suggested_marks,
                "Status": q.status,
                "Quote found in answer": q.quote_ok,
                "Model confidence": round(q.confidence, 2),
                "Evidence quote": q.evidence_quote,
                "Reason": q.reason,
            }
            for q in d["questions"]
        ]
    )
    return head, frame


def decide(choice: str | None, action: str, edited: float | None, reason: str, reviewer: str, ack: bool):
    d = _find_draft(choice)
    if d is None:
        return "Pick a draft.", gr.update()
    flagged = [q.question_no for q in d["questions"] if q.status == "professor_to_check"]
    if action == "approve" and d["final_marks"] is None:
        return "This draft has no total (nothing was scored). Use edit-mark to enter a mark yourself, or reject it.", gr.update()
    if action in {"approve", "edit-mark"} and flagged and not ack:
        return (
            f"Blocked: Q{', Q'.join(map(str, flagged))} are marked **professor to check**. "
            "Review them, tick the box to confirm you did, then approve.",
            gr.update(),
        )
    if action == "edit-mark" and edited is None:
        return "Enter the mark you want to record.", gr.update()
    try:
        state = apply_decision(
            d["submission_id"], action, reviewer or "professor", edited_marks=edited, reason=reason, db_dir=DB
        )
    except Exception as error:
        return f"Could not apply: `{type(error).__name__}: {error}`", gr.update()
    return f"Done: **{action}** recorded, item is now `{state.value}`.", gr.update(choices=draft_choices(False))


# -------------------------------------------------------------- similarity
def run_similarity() -> str:
    if (msg := _need_run()):
        return msg
    flags = detect_similarity_from_items(DESK.results, review_db_path=REV_DB)
    if not flags:
        return "No pairs above the overlap threshold."
    parts = ["Overlap found. **This is a pointer for the professor, not a finding.**"]
    for f in flags:
        parts.append(f"### {html.escape(f.file_a)} and {html.escape(f.file_b)}\nOverlap score {f.score:.2f}. {f.note}.")
        for p in f.passages:
            parts.append(
                f"<table><tr><th>Q{p.question_no}: {html.escape(f.file_a)}</th><th>{html.escape(f.file_b)}</th></tr>"
                f"<tr><td>{html.escape(p.passage_a)}</td><td>{html.escape(p.passage_b)}</td></tr></table>"
            )
    return "\n\n".join(parts)


# ---------------------------------------------------------------- evidence
def show_trace() -> str:
    path = DB / "trace.log"
    return path.read_text(encoding="utf-8") if path.is_file() else "No trace yet."


def show_audit() -> pd.DataFrame:
    rows = _sql(AUD_DB, "SELECT timestamp, submission_id, actor, from_state, to_state, reason FROM audit_log ORDER BY audit_id DESC LIMIT 300")
    return pd.DataFrame(rows, columns=["At", "Submission", "Actor", "From", "To", "Reason"])


def show_eval() -> str:
    path = ROOT / "docs" / "evaluation.md"
    return path.read_text(encoding="utf-8") if path.is_file() else "docs/evaluation.md not found (run scripts/run_all.py)."


def run_failure_demo() -> str:
    from scripts import demo_failures

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        demo_failures.main()
    return buffer.getvalue() or "(no output)"


# --------------------------------------------------------------------- app
def build_app() -> gr.Blocks:
    with gr.Blocks(title="Submission Desk: CS201 Assignment 3") as app:
        gr.Markdown("# Submission Desk: CS201 Assignment 3\nThe system drafts and flags. A person decides every match, deadline, mark and message.")
        status_md = gr.Markdown(ollama_status())
        with gr.Row():
            run_btn = gr.Button("Build and run pipeline (resets all decisions)", variant="primary")
            refresh_btn = gr.Button("Refresh")
        run_msg = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("Queue"):
                summary = gr.Markdown()
                queue = gr.Dataframe(label="Submissions (state comes from the identity database)", interactive=False, wrap=True)
                gr.Markdown("**Students with no matched submission**")
                missing = gr.Dataframe(interactive=False)
                open_only = gr.Checkbox(value=True, label="Show only open human-review items")
                rq = gr.Dataframe(label="Human review queue", interactive=False, wrap=True)

            with gr.Tab("Match (TA)"):
                gr.Markdown("Names and unverified emails only produce **candidates**. You decide.")
                m_pick = gr.Dropdown(label="Unmatched submission", choices=[])
                m_info = gr.Markdown()
                m_student = gr.Dropdown(label="Roster student", choices=[])
                m_who = gr.Textbox(label="Your name", value="ritam.bose")
                m_btn = gr.Button("Confirm match", variant="primary")
                m_msg = gr.Markdown()

            with gr.Tab("Deadlines (professor)"):
                gr.Markdown("Disputed on-time cases. The system never decides these (portal outage claim, WhatsApp channel, superseding late version).")
                d_pick = gr.Dropdown(label="Open deadline decision", choices=[])
                d_info = gr.Markdown()
                d_choice = gr.Radio(
                    ["accept as on time", "apply late penalty", "do not accept"], value="apply late penalty", label="Decision"
                )
                d_note = gr.Textbox(label="Reason (kept on record)")
                d_who = gr.Textbox(label="Your name", value="prof.mitra")
                d_btn = gr.Button("Record decision", variant="primary")
                d_msg = gr.Markdown()
                d_log = gr.Dataframe(label="Decisions recorded", interactive=False)

            with gr.Tab("Messages and extensions"):
                gr.Markdown("The model classifies the five messages. Only an authorised sender can grant, and **only a human confirmation activates** an extension.")
                t_btn = gr.Button("Run triage (needs Ollama)")
                t_msg = gr.Markdown()
                t_table = gr.Dataframe(interactive=False, wrap=True)
                p_pick = gr.Dropdown(label="Proposed extension awaiting confirmation", choices=[])
                p_student = gr.Dropdown(label="Student (if the name could not be resolved)", choices=[])
                p_who = gr.Textbox(label="Your name", value="ritam.bose")
                p_btn = gr.Button("Confirm extension")
                p_msg = gr.Markdown()

            with gr.Tab("Help desk"):
                gr.Markdown("Answers only from the course rules and notes, cites the line used, and passes anything else to the TA.")
                h_q = gr.Textbox(label="Student question", placeholder="Is question 3 compulsory?")
                h_btn = gr.Button("Ask", variant="primary")
                h_ans = gr.Markdown()
                h_cites = gr.Markdown()
                h_all = gr.Button("Run the 8 sample questions")
                h_table = gr.Dataframe(interactive=False, wrap=True)

            with gr.Tab("Marking (professor)"):
                gr.Markdown("Drafts come from a **blind** assessor. Names stay hidden until you choose to reveal them.")
                g_all = gr.Checkbox(label="Assess every matched student (default: the 4 demo students)", value=False)
                g_btn = gr.Button("Generate blind drafts (needs Ollama)")
                g_msg = gr.Markdown()
                reveal = gr.Checkbox(label="Reveal student names", value=False)
                k_pick = gr.Dropdown(label="Draft", choices=[])
                k_head = gr.Markdown()
                k_table = gr.Dataframe(interactive=False, wrap=True)
                k_action = gr.Radio(["approve", "edit-mark", "reject"], value="approve", label="Action")
                k_edit = gr.Number(label="Final mark (for edit-mark)", precision=1)
                k_reason = gr.Textbox(label="Note")
                k_ack = gr.Checkbox(label="I reviewed every question marked 'professor to check'")
                k_who = gr.Textbox(label="Your name", value="prof.mitra")
                k_btn = gr.Button("Apply decision", variant="primary")
                k_msg = gr.Markdown()

            with gr.Tab("Similarity"):
                s_btn = gr.Button("Check overlap between submissions")
                s_out = gr.Markdown()

            with gr.Tab("Evidence"):
                e_trace = gr.Button("Show trace")
                trace_box = gr.Textbox(lines=18, label="trace.log", interactive=False)
                e_audit = gr.Button("Show audit log")
                audit_table = gr.Dataframe(interactive=False, wrap=True)
                e_fail = gr.Button("Run failure demo (no Ollama needed)")
                fail_box = gr.Textbox(lines=14, label="Failure demo output", interactive=False)
                e_eval = gr.Button("Show evaluation report")
                eval_md = gr.Markdown()

        # wiring
        def _refresh():
            q, mi, sm = overview()
            return (
                q, mi, sm, review_queue_table(True), gr.update(choices=match_choices()),
                gr.update(choices=deadline_choices()), deadline_log(), gr.update(choices=pending_choices()),
                gr.update(choices=_roster_choices()), gr.update(choices=draft_choices(False)), ollama_status(),
            )

        refresh_outputs = [queue, missing, summary, rq, m_pick, d_pick, d_log, p_pick, p_student, k_pick, status_md]

        def _run():
            msg, *_ = build_and_run()
            return (msg, *_refresh())

        run_btn.click(_run, outputs=[run_msg, *refresh_outputs])
        refresh_btn.click(_refresh, outputs=refresh_outputs)
        open_only.change(review_queue_table, open_only, rq)

        m_pick.change(match_details, m_pick, [m_info, m_student])
        m_btn.click(confirm_match, [m_pick, m_student, m_who], [m_msg, m_pick]).then(_refresh, outputs=refresh_outputs)

        d_pick.change(deadline_details, d_pick, d_info)
        d_btn.click(record_deadline, [d_pick, d_choice, d_note, d_who], [d_msg, d_pick]).then(_refresh, outputs=refresh_outputs)

        t_btn.click(run_triage, outputs=[t_msg, t_table, p_pick]).then(_refresh, outputs=refresh_outputs)
        p_btn.click(confirm_pending, [p_pick, p_student, p_who], [p_msg, p_pick])

        h_btn.click(ask_help, h_q, [h_ans, h_cites])
        h_all.click(run_all_help, outputs=h_table)

        g_btn.click(generate_drafts, g_all, [g_msg, k_pick])
        reveal.change(lambda r: gr.update(choices=draft_choices(r)), reveal, k_pick)
        k_pick.change(draft_details, [k_pick, reveal], [k_head, k_table])
        k_btn.click(decide, [k_pick, k_action, k_edit, k_reason, k_who, k_ack], [k_msg, k_pick])

        s_btn.click(run_similarity, outputs=s_out)
        e_trace.click(show_trace, outputs=trace_box)
        e_audit.click(show_audit, outputs=audit_table)
        e_fail.click(run_failure_demo, outputs=fail_box)
        e_eval.click(show_eval, outputs=eval_md)
    return app


if __name__ == "__main__":
    build_app().launch()
