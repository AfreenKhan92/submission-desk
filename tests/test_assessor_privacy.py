import csv
import json
import re
from pathlib import Path

from scripts.approve import run_cs201_draft_assessment
from scripts.build_cs201_runtime import build as build_cs201_runtime
from submission_desk.assess_cs201 import BandAssessmentOutput
from submission_desk.orchestrator import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
CS201_PACK = ROOT / "data" / "cs201"


def test_draft_assessment_prompts_contain_no_roster_or_file_identity(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    runtime_dir = tmp_path / "runtime"
    build_cs201_runtime(CS201_PACK, runtime_dir)
    db_dir = tmp_path / "db"
    db_paths = {
        "identity_db_path": db_dir / "identity.sqlite3",
        "submission_db_path": db_dir / "submissions.sqlite3",
        "assessment_db_path": db_dir / "assessment.sqlite3",
        "review_db_path": db_dir / "review.sqlite3",
        "audit_db_path": db_dir / "audit.sqlite3",
        "trace_path": db_dir / "trace.log",
    }
    pipeline_results = run_pipeline(runtime_dir, assess_limit=0, **db_paths)
    capsys.readouterr()
    prompts: list[str] = []

    def record_prompt(prompt: str, schema, system: str | None = None):
        prompts.append(prompt)
        match = re.search(r"Student answer \(Q\d+\):\n(.*)$", prompt, re.DOTALL)
        assert match is not None
        quote = next(
            (line.strip() for line in match.group(1).splitlines() if line.strip()),
            "",
        )
        return schema(
            band="Good",
            evidence_quote=quote,
            reason="Mocked quote-verified answer.",
            confidence=0.9,
        )

    run_cs201_draft_assessment(
        runtime_dir,
        db_dir,
        pipeline_results=pipeline_results,
        ask_fn=record_prompt,
    )

    identity_terms: set[str] = set()
    with (CS201_PACK / "class_list.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            for value in (row["name"], row["roll_no"], row["college_email"]):
                if value:
                    identity_terms.add(value)
            identity_terms.update(
                part for part in row["name"].split() if len(part) > 2
            )
    file_names = {
        json.loads(path.read_text(encoding="utf-8"))["original_filename"]
        for path in (runtime_dir / "submissions").glob("*.meta.json")
    }
    forbidden = {term.casefold() for term in identity_terms | file_names}

    assert prompts
    for prompt in prompts:
        lowered = prompt.casefold()
        assert not [term for term in forbidden if term and term in lowered]
