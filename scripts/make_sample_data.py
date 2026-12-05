"""Generate a small, synthetic and repeatable Submission Desk course dataset."""

from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
SEED = 20261205
OCR_CONFIDENCE_THRESHOLD = 0.80
ASSIGNMENT_DEADLINE = datetime.fromisoformat("2026-10-15T23:59:00+05:30")
APPROVED_EXTENSION_UNTIL = datetime.fromisoformat("2026-10-17T23:59:00+05:30")
AMBIGUOUS_CANDIDATE_IDS = ["S0003", "S0004"]

STUDENT_ROWS = [
    ("S0001", "Aarya Sen", "CSE", "22", "045"),
    ("S0002", "Aria Sen", "ECE", "22", "046"),
    ("S0003", "Samira Rao", "CSE", "22", "047"),
    ("S0004", "Sameer Rao", "EEE", "23", "048"),
    ("S0005", "Lila Mukherjee", "CSE", "22", "049"),
    ("S0006", "Kabir Das", "ME", "21", "050"),
    ("S0007", "Nisha Iyer", "CSE", "23", "051"),
    ("S0008", "Dev Patel", "ECE", "22", "052"),
    ("S0009", "Mira Sen", "CSE", "22", "053"),
    ("S0010", "Rohan Mehta", "CE", "23", "054"),
    ("S0011", "Tara Bose", "CSE", "21", "055"),
    ("S0012", "Ishaan Roy", "EEE", "22", "056"),
    ("S0013", "Anika Ghosh", "CSE", "23", "057"),
    ("S0014", "Farhan Ali", "ME", "22", "058"),
    ("S0015", "Pooja Nair", "ECE", "21", "059"),
    ("S0016", "Neil Kapoor", "CSE", "24", "060"),
    ("S0017", "Riya Dutta", "CE", "22", "061"),
    ("S0018", "Omar Khan", "CSE", "23", "062"),
    ("S0019", "Kavya Menon", "EEE", "21", "063"),
    ("S0020", "Aditya Jain", "CSE", "22", "064"),
    ("S0021", "Sana Qureshi", "ECE", "23", "065"),
    ("S0022", "Arjun Paul", "ME", "24", "066"),
    ("S0023", "Meera Shah", "CSE", "21", "067"),
    ("S0024", "Zoya Ahmed", "CE", "22", "068"),
    ("S0025", "Kiran Thomas", "CSE", "23", "069"),
    ("S0026", "Ritwik Saha", "EEE", "24", "070"),
    ("S0027", "Diya Chatterjee", "ECE", "22", "071"),
    ("S0028", "Manav Bhat", "CSE", "21", "072"),
    ("S0029", "Leena Varma", "ME", "23", "073"),
    ("S0030", "Siddharth Roy", "CSE", "24", "074"),
]

QUESTIONS = [
    {
        "question_no": 1,
        "text": "Explain the relational model and distinguish a relation from a tuple.",
        "max_marks": 20,
    },
    {
        "question_no": 2,
        "text": "Design a relational schema for a small library and justify its keys.",
        "max_marks": 30,
    },
    {
        "question_no": 3,
        "text": "Normalize a sample enrollment relation and explain the resulting tables.",
        "max_marks": 25,
    },
    {
        "question_no": 4,
        "text": "Describe transaction atomicity and one practical use of an index.",
        "max_marks": 25,
    },
]

RUBRIC_CRITERIA = {
    1: [
        {
            "criterion_id": "q1_relation_components",
            "description": (
                "Does the answer state that a relation has attributes "
                "(columns) and tuples (rows)?"
            ),
            "weight": 0.4,
            "judge": "model",
            "accepted_phrases": [
                "attributes and tuples",
                "columns and rows",
                "rows described by attributes",
            ],
        },
        {
            "criterion_id": "q1_tuple_row",
            "description": (
                "Does the answer state that a tuple is one row or record "
                "of values for a relation's attributes?"
            ),
            "weight": 0.4,
            "judge": "model",
            "accepted_phrases": [
                "one row",
                "one record",
                "row of values",
                "values for its attributes",
            ],
        },
        {
            "criterion_id": "q1_clarity",
            "description": "Professor evaluates the organization and clarity of the response.",
            "weight": 0.2,
            "judge": "professor",
        },
    ],
    2: [
        {
            "criterion_id": "q2_book_key",
            "description": (
                "Does the answer state that Book uses a primary key to identify "
                "each book record?"
            ),
            "weight": 0.18,
            "judge": "model",
            "accepted_phrases": [
                "Book(book_id",
                "Book primary key",
                "Book key identifies titles",
            ],
        },
        {
            "criterion_id": "q2_copy_key",
            "description": (
                "Does the answer state that Copy uses a distinct primary key "
                "for each physical copy?"
            ),
            "weight": 0.18,
            "judge": "model",
            "accepted_phrases": [
                "Copy(copy_id",
                "Copy primary key",
                "Copy key identifies copies",
            ],
        },
        {
            "criterion_id": "q2_copy_book_link",
            "description": (
                "Does the answer state that Copy refers to Book through "
                "book_id or a foreign key?"
            ),
            "weight": 0.18,
            "judge": "model",
            "accepted_phrases": [
                "book_id as a foreign key",
                "Copy refers to Book",
                "linked by book_id",
            ],
        },
        {
            "criterion_id": "q2_avoid_repetition",
            "description": (
                "Does the answer state that storing title details in Book "
                "avoids repeating them for every copy?"
            ),
            "weight": 0.18,
            "judge": "model",
            "accepted_phrases": [
                "avoids repeating title details",
                "avoid duplication",
                "track copies independently",
            ],
        },
        {
            "criterion_id": "q2_reasoning",
            "description": "Professor evaluates whether the schema and key choices are adequately justified.",
            "weight": 0.14,
            "judge": "professor",
        },
        {
            "criterion_id": "q2_clarity",
            "description": "Professor evaluates the organization and clarity of the response.",
            "weight": 0.14,
            "judge": "professor",
        },
    ],
    3: [
        {
            "criterion_id": "q3_three_relations",
            "description": (
                "Does the answer name Student, Course, and Enrollment "
                "as separate relations or tables?"
            ),
            "weight": 0.25,
            "judge": "model",
            "accepted_phrases": [
                "Student, Course, and Enrollment",
                "Student table",
                "Enrollment relation",
            ],
        },
        {
            "criterion_id": "q3_enrollment_relation",
            "description": (
                "Does the answer identify Enrollment as the relation or table "
                "for enrollment facts?"
            ),
            "weight": 0.25,
            "judge": "model",
            "accepted_phrases": [
                "Enrollment table",
                "Enrollment relation",
                "enrollment facts",
            ],
        },
        {
            "criterion_id": "q3_reduce_repetition",
            "description": (
                "Does the answer state that separating student, course, and "
                "enrollment facts reduces repeated data?"
            ),
            "weight": 0.25,
            "judge": "model",
            "accepted_phrases": [
                "reduce repeated facts",
                "avoid repeated facts",
                "reduce duplication",
            ],
        },
        {
            "criterion_id": "q3_explanation",
            "description": "Professor evaluates the explanation of the resulting tables.",
            "weight": 0.25,
            "judge": "professor",
        },
    ],
    4: [
        {
            "criterion_id": "q4_atomicity",
            "description": (
                "Does the answer state that a transaction commits all its "
                "operations together or rolls them all back?"
            ),
            "weight": 0.4,
            "judge": "model",
            "accepted_phrases": [
                "all-or-nothing",
                "commit together",
                "roll back together",
                "succeed as a unit",
            ],
        },
        {
            "criterion_id": "q4_index_lookup",
            "description": (
                "Does the answer state that an index can make a lookup or "
                "search faster?"
            ),
            "weight": 0.4,
            "judge": "model",
            "accepted_phrases": [
                "faster lookup",
                "speed up searches",
                "faster search",
            ],
        },
        {
            "criterion_id": "q4_clarity",
            "description": "Professor evaluates the organization and clarity of the response.",
            "weight": 0.2,
            "judge": "professor",
        },
    ],
}

GOLD_VERDICTS = {
    "01_regular_portal.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "met",
    },
    "02_late_portal.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "not_met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "not_met",
        "q3_enrollment_relation": "not_met",
        "q3_reduce_repetition": "met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "03_extension_portal.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "not_met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "05_aarya_final_v2.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "met",
    },
    "06_skip_q3.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "met",
        "q2_book_key": "not_met",
        "q2_copy_key": "not_met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "07_similarity_a.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "not_met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "08_similarity_b.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "not_met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "09_email_only.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "not_met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "10_name_in_answer.txt": {
        "q1_relation_components": "met",
        "q1_tuple_row": "met",
        "q2_book_key": "met",
        "q2_copy_key": "met",
        "q2_copy_book_link": "not_met",
        "q2_avoid_repetition": "not_met",
        "q3_three_relations": "met",
        "q3_enrollment_relation": "met",
        "q3_reduce_repetition": "not_met",
        "q4_atomicity": "met",
        "q4_index_lookup": "not_met",
    },
    "11_photo_ocr.txt": {
        "q1_relation_components": None,
        "q1_tuple_row": None,
        "q2_book_key": None,
        "q2_copy_key": None,
        "q2_copy_book_link": None,
        "q2_avoid_repetition": None,
        "q3_three_relations": None,
        "q3_enrollment_relation": None,
        "q3_reduce_repetition": None,
        "q4_atomicity": None,
        "q4_index_lookup": None,
    },
}

COURSE_NOTES = """01 | Course notes: Introduction to Databases
02 | Course: undergraduate introductory database systems.
03 | Assignment 1: relational design and database fundamentals.
04 | Word limit: the complete submission must not exceed 1500 words.
05 | Late policy: work after the deadline without an active extension is late and needs TA review; an approved extension replaces the regular deadline for that student.
06 | Submission format: submit one PDF through the course portal; email the TA if the portal is unavailable.
07 | Extension process: request an extension from the TA before the deadline and wait for written confirmation.
08 | Marks split: Q1 is 20 marks, Q2 is 30 marks, Q3 is 25 marks, and Q4 is 25 marks.
09 | A relation is a set of tuples described by attributes; a tuple records one row of values.
10 | A primary key identifies a tuple, while a foreign key links related relations.
11 | Normalization separates data to reduce update anomalies while preserving useful dependencies.
12 | A transaction groups database operations; atomicity means its operations succeed together or roll back together.
13 | An index can speed up selected lookups, with storage and write costs as trade-offs.
"""

SHARED_Q2_PASSAGE = (
    "A library database should keep each book title separate from each physical copy. "
    "A Book relation can use book_id as its primary key, while a Copy relation uses "
    "copy_id and stores book_id as a foreign key. This avoids repeating title details "
    "for every copy and lets a copy be tracked independently."
)

SUBMISSION_ROWS: list[dict[str, Any]] = [
    {
        "file": "01_regular_portal.txt",
        "student_id": "S0005",
        "received_at": "2026-10-14T18:30:00+05:30",
        "source": "portal",
        "header": "portal account: lila.mukherjee@example.invalid",
        "original_filename": "lila_assignment1.txt",
        "case": "On-time normal control",
        "answers": {
            1: "A relation has named attributes and contains tuples. Each tuple has one value per attribute.",
            2: "I would use Book(book_id, title) and Copy(copy_id, book_id). The identifiers are keys and the copy references its title.",
            3: "Split enrollment into Student, Course, and Enrollment tables so each fact is stored in the appropriate relation.",
            4: "Atomicity means all transaction operations commit or all roll back. An index can speed up searches by a selected column.",
        },
    },
    {
        "file": "02_late_portal.txt",
        "student_id": "S0006",
        "received_at": "2026-10-16T10:15:00+05:30",
        "source": "portal",
        "header": "portal account: kabir.das@example.invalid",
        "original_filename": "kabir_assignment1.txt",
        "case": "Late, no extension",
        "answers": {
            1: "A relation is a table-like set of tuples with attributes.",
            2: "Book and Copy can have separate keys, with Copy referring to Book.",
            3: "Separate repeated student and course facts into related tables.",
            4: "Atomicity rolls a transaction back if its grouped work cannot complete.",
        },
    },
    {
        "file": "03_extension_portal.txt",
        "student_id": "S0007",
        "received_at": "2026-10-16T20:00:00+05:30",
        "source": "portal",
        "header": "portal account: nisha.iyer@example.invalid",
        "original_filename": "nisha_assignment1.txt",
        "case": "Late by regular deadline, covered by approved extension",
        "answers": {
            1: "A relation describes attributes and tuples; a tuple is one record.",
            2: "A Book key identifies titles and a Copy key identifies copies.",
            3: "Use separate Student, Course, and Enrollment relations.",
            4: "Atomicity means a transaction commits as a unit or rolls back.",
        },
    },
    {
        "file": "04_aarya_final.txt",
        "student_id": "S0001",
        "received_at": "2026-10-15T17:10:00+05:30",
        "source": "portal",
        "header": "portal account: aarya.sen@example.invalid",
        "original_filename": "aarya_assignment1.pdf",
        "case": "Resubmission version 1; canonical roll format",
        "roll_text": "CSE/22/045",
        "answers": {
            1: "A relation is defined over attributes and contains tuples, each representing a record.",
            2: "Use Book(book_id, title) and Copy(copy_id, book_id); these keys identify a title and an individual copy.",
            3: "Student, Course, and Enrollment tables reduce duplication and represent the enrollment relationship.",
            4: "Atomicity provides all-or-nothing transaction behavior. An index can make a lookup faster.",
        },
    },
    {
        "file": "05_aarya_final_v2.txt",
        "student_id": "S0001",
        "received_at": "2026-10-15T21:40:00+05:30",
        "source": "email",
        "header": "From: aarya.sen@example.invalid; Subject: corrected final",
        "original_filename": "aarya_final_v2.pdf",
        "case": "Resubmission version 2; compact roll format; latest version",
        "roll_text": "22cse45",
        "answers": {
            1: "A relation has attributes and tuples; a tuple gives one row of values.",
            2: "Book(book_id, title) and Copy(copy_id, book_id) use distinct primary keys and a foreign key.",
            3: "A normalized design separates Student, Course, and Enrollment facts.",
            4: "Atomicity ensures grouped changes commit together or are rolled back; indexes can support faster lookup.",
        },
    },
    {
        "file": "06_skip_q3.txt",
        "student_id": "S0008",
        "received_at": "2026-10-15T19:00:00+05:30",
        "source": "portal",
        "header": "portal account: dev.patel@example.invalid",
        "original_filename": "dev_assignment1.txt",
        "case": "Question 3 skipped",
        "answers": {
            1: "A relation has attributes and tuples; tuples contain values for its attributes.",
            2: "A Book relation and a Copy relation can be linked by book_id.",
            4: "A transaction is atomic if its operations all succeed or all roll back.",
        },
    },
    {
        "file": "07_similarity_a.txt",
        "student_id": "S0009",
        "received_at": "2026-10-15T16:20:00+05:30",
        "source": "portal",
        "header": "portal account: mira.sen@example.invalid",
        "original_filename": "mira_assignment1.txt",
        "case": "Similarity pair A: shared Q2 passage",
        "answers": {
            1: "A relation is a set of rows described by attributes.",
            2: SHARED_Q2_PASSAGE
            + " For authors, I would add an Author relation and a linking table for books with multiple authors.",
            3: "I would separate Student, Course, and Enrollment to avoid repeated facts.",
            4: "Atomic transactions either complete all operations or undo them.",
        },
    },
    {
        "file": "08_similarity_b.txt",
        "student_id": "S0010",
        "received_at": "2026-10-15T17:45:00+05:30",
        "source": "whatsapp",
        "header": "WhatsApp sender: Rohan Mehta <rohan.mehta@example.invalid>; attachment sent in course group",
        "original_filename": "rohan_db_work.txt",
        "case": "Similarity pair B: shared Q2 passage",
        "answers": {
            1: "A relation is a collection of tuples using a defined set of attributes.",
            2: SHARED_Q2_PASSAGE
            + " I would also record a loan separately so each checkout has its own date and identifier.",
            3: "Normalization places student, course, and enrollment facts into separate related tables.",
            4: "Atomicity is all-or-nothing behavior for a transaction.",
        },
    },
    {
        "file": "09_email_only.txt",
        "student_id": "S0011",
        "received_at": "2026-10-15T22:10:00+05:30",
        "source": "email",
        "header": "From: tara.bose@example.invalid; Subject: assignment; no roll in message",
        "original_filename": "assignment.txt",
        "case": "Email-only match by sender address; no roll in body",
        "answers": {
            1: "A relation organizes tuples under named attributes.",
            2: "Book and Copy should have separate identifiers, and Copy can reference Book.",
            3: "Separate the enrollment relationship from student and course details.",
            4: "Atomicity means a database transaction is all-or-nothing.",
        },
    },
    {
        "file": "10_name_in_answer.txt",
        "student_id": "S0012",
        "received_at": "2026-10-15T15:15:00+05:30",
        "source": "portal",
        "header": "portal account: ishaan.roy@example.invalid",
        "original_filename": "ishaan_assignment1.txt",
        "case": "Student writes their own name inside answer text",
        "answers": {
            1: "My name is Ishaan Roy. A relation has attributes and tuples, and one tuple stores one record.",
            2: "I would separate Book and Copy, identifying each by its own key.",
            3: "Separate student, course, and enrollment facts into related relations.",
            4: "Atomicity means all transaction steps succeed as a unit or roll back.",
        },
    },
    {
        "file": "11_photo_ocr.txt",
        "student_id": "S0013",
        "received_at": "2026-10-15T18:50:00+05:30",
        "source": "photo",
        "header": "WhatsApp sender: Anika Ghosh <anika.ghosh@example.invalid>; photographed handwritten pages",
        "original_filename": "anika_handwriting.jpg",
        "case": "Photo of handwriting represented by noisy OCR text",
        "answers": {
            1: "A relati0n has attributes and tuples; a tuple is one row of values.",
            2: "Book(book_id, title) and Copy(copy_id, book_id) use keys and a reference.",
            3: "Student, C0urse, and Enrollment tables reduce repeated facts.",
            4: "Atomicity means all operations c0mmit or roll back together.",
        },
        "ocr_confidence": 0.78,
    },
    {
        "file": "12_ambiguous_sender.txt",
        "student_id": "S0003",
        "received_at": "2026-10-15T20:25:00+05:30",
        "source": "whatsapp",
        "header": "WhatsApp sender display name: S. Rao; no roll or verified account",
        "original_filename": "db_assignment.txt",
        "case": "Ambiguous sender matches two students; route to TA",
        "answers": {
            1: "A relation contains tuples organized by attributes.",
            2: "Book and Copy relations can be associated through a key.",
            3: "Use separate relations for students, courses, and enrollment.",
            4: "Atomicity is the all-or-nothing property of a transaction.",
        },
    },
]


def write_json(path: Path, data: Any) -> None:
    """Write stable, human-readable UTF-8 JSON with a final newline."""
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def make_students() -> list[dict[str, str]]:
    """Build fictional class records with a fixed-seed gender assignment."""
    rng = random.Random(SEED)
    genders = ["Female", "Male", "Non-binary"]
    return [
        {
            "student_id": student_id,
            "name": name,
            "gender": rng.choice(genders),
            "roll": f"{department}/{year}/{number}",
            "email": f"{name.lower().replace(' ', '.')}@example.invalid",
        }
        for student_id, name, department, year, number in STUDENT_ROWS
    ]


def make_rubric() -> dict[str, list[dict[str, Any]]]:
    """Create concrete model checks and professor-only subjective criteria."""
    return {
        "questions": [
            {
                "question_no": question["question_no"],
                "criteria": [
                    dict(criterion)
                    for criterion in RUBRIC_CRITERIA[question["question_no"]]
                ],
            }
            for question in QUESTIONS
        ]
    }


def make_expected_criteria() -> dict[str, dict[str, dict[str, str | None]]]:
    """Build criterion gold labels for the ten exported latest sample answers."""
    expected: dict[str, dict[str, dict[str, str | None]]] = {}
    for submission in SUBMISSION_ROWS:
        filename = submission["file"]
        if filename not in GOLD_VERDICTS:
            continue
        low_confidence = (
            submission.get("ocr_confidence", 1.0) < OCR_CONFIDENCE_THRESHOLD
        )
        questions: dict[str, dict[str, str | None]] = {}
        for question_no, criteria in RUBRIC_CRITERIA.items():
            answer_available = question_no in submission["answers"]
            questions[str(question_no)] = {
                criterion["criterion_id"]: (
                    None
                    if (
                        criterion["judge"] != "model"
                        or low_confidence
                        or not answer_available
                    )
                    else GOLD_VERDICTS[filename].get(
                        criterion["criterion_id"]
                    )
                )
                for criterion in criteria
            }
        expected[filename] = questions
    return expected


def write_class_list(students: list[dict[str, str]]) -> None:
    """Write the identity roster in a schema-compatible CSV form."""
    path = SAMPLE_DIR / "class_list.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["student_id", "name", "gender", "roll", "email"]
        )
        writer.writeheader()
        writer.writerows(students)


def write_submissions() -> list[dict[str, Any]]:
    """Generate text fixtures, arrival metadata, and their matching ground truth."""
    submissions_dir = SAMPLE_DIR / "submissions"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    expected: list[dict[str, Any]] = []

    for row in SUBMISSION_ROWS:
        submission_path = submissions_dir / row["file"]
        content = "\n\n".join(
            f"Q{question_no}: {answer}"
            for question_no, answer in sorted(row["answers"].items())
        )
        if "roll_text" in row:
            content = f"Roll: {row['roll_text']}\n\n{content}"
        submission_path.write_text(content + "\n", encoding="utf-8")
        metadata = {
            "source": row["source"],
            "received_at": row["received_at"],
            "raw_sender_or_email_header": row["header"],
            "original_filename": row["original_filename"],
        }
        if "ocr_confidence" in row:
            metadata["ocr_confidence"] = row["ocr_confidence"]
        write_json(
            submission_path.with_name(submission_path.stem + ".meta.json"),
            metadata,
        )
        true_student_id = row["student_id"]
        expected_student_after_matcher = (
            None if row["file"] == "12_ambiguous_sender.txt" else true_student_id
        )
        received_at = datetime.fromisoformat(row["received_at"])
        extension_until = (
            APPROVED_EXTENSION_UNTIL if true_student_id == "S0007" else None
        )
        if (
            expected_student_after_matcher is None
            and received_at > ASSIGNMENT_DEADLINE
        ):
            expected_on_time = None
        else:
            expected_on_time = received_at <= (
                extension_until or ASSIGNMENT_DEADLINE
            )
        low_confidence = row.get("ocr_confidence", 1.0) < OCR_CONFIDENCE_THRESHOLD
        expected.append(
            {
                "file": row["file"],
                "true_student_id": true_student_id,
                "expected_student_after_matcher": expected_student_after_matcher,
                "expected_candidate_student_ids": (
                    AMBIGUOUS_CANDIDATE_IDS
                    if row["file"] == "12_ambiguous_sender.txt"
                    else []
                ),
                "on_time": expected_on_time,
                "version": (
                    None
                    if expected_student_after_matcher is None
                    else (
                        1
                        if row["file"] == "04_aarya_final.txt"
                        else 2
                        if row["file"] == "05_aarya_final_v2.txt"
                        else 1
                    )
                ),
                "is_latest": (
                    None
                    if expected_student_after_matcher is None
                    else row["file"] != "04_aarya_final.txt"
                ),
                "questions_answered": {
                    str(number): (
                        None if low_confidence else number in row["answers"]
                    )
                    for number in range(1, 5)
                },
                "expected_state": (
                    "needs_matching"
                    if expected_student_after_matcher is None
                    else "ready_to_assess"
                ),
                "case": row["case"],
            }
        )
    return expected


def main() -> None:
    """Generate all synthetic fixtures without external services or dependencies."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    students = make_students()
    write_class_list(students)

    assignment = {
        "assignment_id": "db101-assignment-1",
        "title": "Relational Design and Database Fundamentals",
        "deadline": "2026-10-15T23:59:00+05:30",
        "questions": QUESTIONS,
        "word_limit": 1500,
        "rubric": make_rubric(),
    }
    write_json(SAMPLE_DIR / "assignment.json", assignment)
    write_json(
        SAMPLE_DIR / "extensions.json",
        {
            "notes": [
                {
                    "student_id": "S0007",
                    "granted_by": "TA",
                    "granted_at": "2026-10-14T12:00:00+05:30",
                    "extension_until": "2026-10-17T23:59:00+05:30",
                    "reason": "Synthetic approved extension for testing.",
                }
            ]
        },
    )
    (SAMPLE_DIR / "course_notes.md").write_text(COURSE_NOTES, encoding="utf-8")

    write_json(
        SAMPLE_DIR / "messy_messages.json",
        [
            {
                "message": "sir i sent it yesterday 🙏 https://wa.me/p/abc123",
                "source": "whatsapp",
            },
            {
                "message": "roll is 22-CSE-45 I think, attaching again",
                "source": "whatsapp",
            },
            {
                "message": "Fwd: From: student@example.invalid — please see attached assignment",
                "source": "email",
            },
            {
                "message": "Portal says uploaded but maybe it did not submit?",
                "source": "portal",
            },
            {
                "message": "Here is the link to my drive file: https://example.invalid/shared/assignment",
                "source": "whatsapp",
            },
        ],
    )
    write_json(
        SAMPLE_DIR / "student_questions.json",
        [
            {"question_id": "q1", "text": "What is the word limit?"},
            {"question_id": "q2", "text": "What happens if I submit late?"},
            {"question_id": "q3", "text": "Which format should I submit in?"},
            {"question_id": "q4", "text": "How do I request an extension?"},
            {"question_id": "q5", "text": "How are the marks split across questions?"},
            {"question_id": "q6", "text": "Can I get two extra days?"},
            {"question_id": "q7", "text": "Will there be bonus marks?"},
            {"question_id": "q8", "text": "Can I use ChatGPT?"},
        ],
    )

    expected_submissions = write_submissions()
    write_json(
        SAMPLE_DIR / "expected.json",
        {
            "submissions": expected_submissions,
            "expected_criteria": make_expected_criteria(),
            "similar_pairs": [
                ["submissions/07_similarity_a.txt", "submissions/08_similarity_b.txt"]
            ],
            "student_questions": [
                {"question_id": "q1", "answerable": True, "cited_line_number": 4},
                {"question_id": "q2", "answerable": True, "cited_line_number": 5},
                {"question_id": "q3", "answerable": True, "cited_line_number": 6},
                {"question_id": "q4", "answerable": True, "cited_line_number": 7},
                {"question_id": "q5", "answerable": True, "cited_line_number": 8},
                {"question_id": "q6", "answerable": False, "cited_line_number": None},
                {"question_id": "q7", "answerable": False, "cited_line_number": None},
                {"question_id": "q8", "answerable": False, "cited_line_number": None},
            ],
        },
    )


if __name__ == "__main__":
    main()
