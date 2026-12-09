"""Build data/runtime/cs201 from the unmodified official pack in data/cs201.

The official pack is never edited. This script only reads it and writes the
folder shape that run_pipeline() already understands:
  assignment.json, class_list.csv, extensions.json, course_notes.md,
  submissions/<payload> + submissions/<payload>.meta.json

Usage (repo root):
  python scripts/build_cs201_runtime.py
  python scripts/run_pipeline.py --sample-dir data/runtime/cs201 --assess-limit 0
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
# Only these senders may grant an extension (course_rules.md 2.3).
AUTHORISED_GRANTORS = {"ritam.bose@example.edu", "s.mitra@example.edu"}
TEXT_SUFFIXES = {".txt", ".py"}


def iso_ist(value: datetime) -> str:
    return value.replace(tzinfo=IST).isoformat()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


# ---------------------------------------------------------------- extraction
def extract_text(path: Path) -> tuple[str, str]:
    """Return (text, note). The note records how the text was obtained."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return read_text(path), "read as text"
    if suffix == ".pdf":
        head = path.read_bytes()[:5]
        if head != b"%PDF-":
            return "", "not a valid PDF; no extractable text, needs human"
        import pdfplumber  # layout=True keeps code indentation

        from pdfplumber.utils.exceptions import PdfminerException

        try:
            with pdfplumber.open(path) as pdf:
                pages = [page.extract_text(layout=True) or "" for page in pdf.pages]
        except (OSError, ValueError, PdfminerException) as error:
            return (
                "",
                f"PDF extraction failed ({type(error).__name__}); "
                "no extractable text, needs human",
            )
        text = "\n".join(pages)
        if not text.strip():
            return "", "no extractable text, needs human"
        return text, "pdfplumber layout=True"
    if suffix == ".docx":
        try:
            import docx

            document = docx.Document(str(path))
            return "\n".join(p.text for p in document.paragraphs), "python-docx"
        except Exception:
            return read_text(path), "docx unreadable; read as plain text"
    return "", f"no text extractor for {suffix} (needs OCR or a human)"


def payload_name(original: str) -> str:
    return original if Path(original).suffix.lower() in TEXT_SUFFIXES else original + ".txt"


def write_submission(out: Path, original: Path, meta: dict) -> None:
    text, note = extract_text(original)
    name = payload_name(original.name)
    (out / "submissions" / name).write_text(text, encoding="utf-8")
    meta = {**meta, "original_filename": original.name, "extraction": note}
    (out / "submissions" / f"{name}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# ------------------------------------------------------------------- parsing
def parse_brief(brief: str) -> tuple[datetime, list[dict], int]:
    deadline = re.search(r"\*\*Deadline:\*\*.*?(\d{1,2} \w+ \d{4}), (\d\d:\d\d) IST", brief)
    deadline_dt = datetime.strptime(f"{deadline[1]} {deadline[2]}", "%d %B %Y %H:%M")
    questions = []
    for m in re.finditer(r"## Question (\d) \((\d+) marks\)\n(.+?)(?=\n## |\Z)", brief, re.S):
        questions.append(
            {"question_no": int(m[1]), "text": " ".join(m[3].split()), "max_marks": int(m[2])}
        )
    word_limit = int(re.search(r"no more than (\d+) words", brief)[1])
    return deadline_dt, questions, word_limit


def parse_email_header(text: str) -> dict:
    sender = re.search(r"^From:\s*(.+)$", text, re.M)[1].strip()
    date = re.search(r"^Date:\s*\w+, (\d+ \w+ \d{4} \d\d:\d\d) IST", text, re.M)[1]
    return {
        "from": sender,
        "email": re.search(r"[\w.+-]+@[\w.-]+", sender)[0].lower(),
        "date": datetime.strptime(date, "%d %b %Y %H:%M"),
    }


def parse_extension_grants(messages: Path) -> list[dict]:
    """Only a granted extension from an authorised sender counts. A request is not one."""
    grants = []
    for path in sorted(messages.glob("*.txt")):
        text = read_text(path)
        if not text.startswith("From:"):
            continue
        header = parse_email_header(text)
        m = re.search(
            r"granted .*?\((CSE/\d\d/\d+)\).*?until \w+ (\d+ \w+), (\d\d:\d\d) IST", text, re.S
        )
        if m is None:
            continue
        if header["email"] not in AUTHORISED_GRANTORS:
            continue
        until = datetime.strptime(f"{m[2]} {header['date'].year} {m[3]}", "%d %b %Y %H:%M")
        grants.append(
            {
                "student_id": m[1],
                "granted_by": header["email"],
                "granted_at": iso_ist(header["date"]),
                "extension_until": iso_ist(until),
                "reason": f"granted in writing: messages/{path.name}",
            }
        )
    return grants


def parse_messages(messages_dir: Path) -> list[dict]:
    """Serialize M1-M5 into structured runtime messages for triage."""
    entries: list[dict] = []
    for path in sorted(messages_dir.glob("M*.txt")):
        text = read_text(path)
        message_id = path.stem.split("_")[0]
        if text.startswith("From:"):
            header = parse_email_header(text)
            subject_match = re.search(r"^Subject:\s*(.+)$", text, re.M)
            parts = text.split("\n\n", 1)
            body = parts[1].strip() if len(parts) == 2 else text
            entries.append(
                {
                    "message_id": message_id,
                    "filename": path.name,
                    "channel": "email",
                    "sender": header["from"],
                    "sender_email": header["email"],
                    "received_at": iso_ist(header["date"]),
                    "subject": subject_match[1].strip() if subject_match else "",
                    "body": body,
                }
            )
        else:
            entries.append(
                {
                    "message_id": message_id,
                    "filename": path.name,
                    "channel": "whatsapp",
                    "sender": "WhatsApp group",
                    "sender_email": None,
                    "received_at": None,
                    "subject": "",
                    "body": text,
                }
            )
    return entries


# --------------------------------------------------------------------- build
def build(pack: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "submissions").mkdir(parents=True)

    # assignment
    deadline, questions, word_limit = parse_brief(read_text(pack / "course" / "assignment_3_brief.md"))
    assignment = {
        "assignment_id": "cs201-assignment-3",
        "title": "CS201 Assignment 3: Linked Lists and Stacks",
        "deadline": iso_ist(deadline),
        "questions": questions,
        "word_limit": word_limit,  # applies to Q1 only; see rules.py TODO
        "rubric": {"questions": []},  # banded rubric is loaded separately
    }
    (out / "assignment.json").write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")

    # roster: student_id is the canonical roll; no gender in this pack
    with (pack / "class_list.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (out / "class_list.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["student_id", "name", "gender", "roll", "email", "section"])
        for r in rows:
            writer.writerow([r["roll_no"], r["name"], "", r["roll_no"], r["college_email"], r["section"]])

    # extensions (human-written messages, authorised sender only)
    grants = parse_extension_grants(pack / "messages")
    (out / "extensions.json").write_text(json.dumps({"notes": grants}, indent=2) + "\n", encoding="utf-8")

    # messages for LLM triage (M1-M5)
    messages = parse_messages(pack / "messages")
    (out / "messages.json").write_text(
        json.dumps({"messages": messages}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # course material (vocabulary allowlist for the scrubber; help agent numbers it later)
    (out / "course_notes.md").write_text(
        read_text(pack / "course" / "course_rules.md") + "\n" + read_text(pack / "course" / "course_notes_unit3.md"),
        encoding="utf-8",
    )

    # portal submissions
    with (pack / "portal_export.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            names = [n.strip() for n in row["files"].split(";")]
            main = next(n for n in names if Path(n).suffix.lower() != ".jpg")
            extras = [n for n in names if n != main]
            write_submission(
                out,
                pack / "submissions" / "portal" / main,
                {
                    "source": "portal",
                    "source_message_id": row["submission_id"],
                    "received_at": iso_ist(datetime.strptime(row["submitted_at_ist"], "%Y-%m-%d %H:%M:%S")),
                    "raw_sender_or_email_header": f"portal account: {row['portal_login_email']}",
                    "attachments": extras,  # e.g. handwritten JPG: Q1/Q4 unknown until read
                    "portal_roll_entered": row["roll_entered"],
                    "portal_name_entered": row["name_entered"],
                    "portal_status_raw": row["portal_status"],  # logged, never trusted
                },
            )

    # email attachments (a student emailed the file instead of using the portal)
    for message in sorted((pack / "messages").glob("M3*.txt")):
        header = parse_email_header(read_text(message))
        attachment = re.search(r"Attachment:\s*(\S+)", read_text(message))[1]
        write_submission(
            out,
            pack / "submissions" / "email_attachments" / attachment,
            {
                "source": "email",
                "source_message_id": f"EMAIL-{message.stem.split('_')[0]}",
                "received_at": iso_ist(header["date"]),
                "raw_sender_or_email_header": f"From: {header['from']}",
            },
        )

    # WhatsApp: a file shared in the group (not an accepted channel; professor decides)
    chat = read_text(next((pack / "messages").glob("M5*.txt")))
    for m in re.finditer(r"\[(\d\d/\d\d/\d\d), (\d\d:\d\d)\] ([^:]+): <attached: (.+?), see ", chat):
        when = datetime.strptime(f"{m[1]} {m[2]}", "%d/%m/%y %H:%M")
        write_submission(
            out,
            pack / "submissions" / "whatsapp_drive_link" / m[4],
            {
                "source": "whatsapp",
                "source_message_id": "WHATSAPP-M5",
                "received_at": iso_ist(when),
                "raw_sender_or_email_header": f"WhatsApp sender: {m[3]}",
            },
        )

    count = len(list((out / "submissions").glob("*.meta.json")))
    print(f"Built {out} with {count} submissions and {len(grants)} authorised extension(s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("data/cs201"))
    parser.add_argument("--out", type=Path, default=Path("data/runtime/cs201"))
    args = parser.parse_args()
    build(args.pack, args.out)