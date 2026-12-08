import ast
from pathlib import Path

from scripts.grade_cs201_assess import build_report
from submission_desk.assess_cs201 import QuestionBandDraft
from submission_desk.help_agent import HelpOutcome

ROOT = Path(__file__).resolve().parents[1]


def _tree_string_constants(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_pipeline_source_does_not_reference_cs201_truth() -> None:
    source_files = list((ROOT / "src" / "submission_desk").rglob("*.py"))
    assert source_files
    for path in source_files:
        constants = _tree_string_constants(path)
        assert not any(
            "cs201_truth" in value
            or "expected_bands.json" in value
            or "expected_help.json" in value
            for value in constants
        ), path


def test_only_assessment_grader_names_new_truth_files() -> None:
    grader = ROOT / "scripts" / "grade_cs201_assess.py"
    assert {
        "expected_bands.json",
        "expected_help.json",
    } <= _tree_string_constants(grader)
    for path in (ROOT / "scripts").glob("*.py"):
        if path != grader:
            constants = _tree_string_constants(path)
            assert "expected_bands.json" not in constants
            assert "expected_help.json" not in constants


def test_grader_reports_missing_owner_references_and_keeps_failures_visible(
    tmp_path: Path,
) -> None:
    (tmp_path / "expected_bands.json").write_text(
        '{"assessments":[{"student_label":"Sneha","question_no":2,'
        '"accepted_bands":["Partial"],"reference_by_owner":true}]}',
        encoding="utf-8",
    )
    (tmp_path / "expected_help.json").write_text(
        '{"questions":[{"question_id":"SQ1","route":"answered",'
        '"must_contain":["200-word limit"],"reference_by_owner":true}]}',
        encoding="utf-8",
    )
    drafts = [
        {
            "student_name": "Sneha Biswas",
            "questions": [
                QuestionBandDraft(
                    token="token",
                    question_no=2,
                    band="Good",
                    evidence_quote="",
                    reason="",
                    confidence=0.8,
                    status="professor_to_check",
                    suggested_marks=None,
                    quote_ok=True,
                )
            ],
        }
    ]
    help_outcomes = [
        HelpOutcome(
            question_id="SQ1",
            question="word limit?",
            route="TA",
            answer_or_route="Routed to TA queue",
            cited_lines=(),
            retrieved_lines=(),
        )
    ]

    report = build_report(drafts, help_outcomes, truth_dir=tmp_path)

    assert "FAIL (expected Partial; got Good/professor_to_check)" in report
    assert "FAIL (expected answered: 200-word limit; got TA:" in report
    assert "Overall reference agreement: **0/2 (0.0%)**." in report
