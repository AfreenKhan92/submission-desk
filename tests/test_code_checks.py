from pathlib import Path
import importlib
import sys

import pytest

from submission_desk import code_checks
from submission_desk import assessment_store
from submission_desk.assess_cs201 import (
    BandAssessmentOutput,
    RubricBand,
    assess_blind_answer,
    get_band_drafts,
)
from submission_desk.code_checks import (
    check_code_answer,
    q1_factual_errors,
    space_claim_mismatch,
)
from submission_desk.schemas import BlindAnswer


IN_PLACE_REVERSE = """
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next

def reverse_list(head):
    previous = None
    current = head
    while current:
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous
"""

STACK_BALANCED = """
def is_balanced(text):
    pairs = {')': '(', ']': '[', '}': '{'}
    stack = []
    for char in text:
        if char in '([{':
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return len(stack) == 0
"""


def test_sneha_like_reverse_loop_times_out() -> None:
    answer = """
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
def reverse_list(head):
    previous = None
    current = head
    while current:
        current.next = previous
        previous = current
    return previous
"""
    result = check_code_answer(answer, 2)

    assert result.timed_out
    assert result.status == "professor_to_check"
    assert result.suggested_band == "Partial"


def test_correct_reverse_reuses_nodes_in_place() -> None:
    result = check_code_answer(IN_PLACE_REVERSE, 2)

    assert result.defined and result.parses
    assert result.all_tests_pass
    assert result.in_place
    assert result.suggested_band == "Excellent"
    assert result.status == "draft"


def test_reverse_that_allocates_new_nodes_is_not_in_place() -> None:
    answer = """
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
def reverse_list(head):
    values = []
    while head:
        values.append(head.value)
        head = head.next
    result = None
    for value in values:
        result = Node(value, result)
    return result
"""
    result = check_code_answer(answer, 2)

    assert result.all_tests_pass
    assert result.in_place is False
    assert result.suggested_band == "Good"
    assert result.status == "professor_to_check"


def test_counters_only_balancer_is_capped_and_reviewed() -> None:
    answer = """
def is_balanced(text):
    count = 0
    for char in text:
        if char == '(':
            count += 1
        elif char == ')':
            count -= 1
            if count < 0:
                return False
    return count == 0
"""
    result = check_code_answer(answer, 3)

    assert not result.uses_stack
    assert result.suggested_band == "Partial"
    assert result.status == "professor_to_check"
    assert not result.all_tests_pass


def test_non_parsing_answer_routes_to_professor() -> None:
    result = check_code_answer("def is_balanced(:\n    return True", 3)

    assert not result.parses
    assert result.status == "professor_to_check"
    assert result.suggested_band == "unclear"


def test_code_checks_import_and_run_after_platform_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_platform = sys.platform
    monkeypatch.setattr(sys, "platform", "darwin")
    importlib.reload(code_checks)
    monkeypatch.setattr(sys, "platform", current_platform)

    result = code_checks.check_code_answer(IN_PLACE_REVERSE, 2)

    assert result.all_tests_pass


def test_hostile_student_code_is_flagged_or_stopped() -> None:
    infinite = check_code_answer(
        "def reverse_list(head):\n    while True:\n        pass\n", 2
    )
    huge_print = check_code_answer(
        "def reverse_list(head):\n"
        "    while True:\n"
        "        print('x')\n",
        2,
    )
    input_call = check_code_answer(
        "def reverse_list(head):\n    return input()\n", 2
    )
    unsafe_import = check_code_answer(
        'import os\nos.system("echo x")\n'
        "def reverse_list(head):\n    return head\n",
        2,
    )
    syntax_error = check_code_answer("def reverse_list(:\n    pass\n", 2)

    assert infinite.status == "professor_to_check"
    assert infinite.timed_out
    assert huge_print.status == "professor_to_check"
    assert input_call.status == "professor_to_check"
    assert "NameError" in (input_call.exception or "")
    assert unsafe_import.status == "professor_to_check"
    assert "unsupported import" in unsafe_import.reason
    assert not syntax_error.parses


def test_code_questions_do_not_call_the_model(tmp_path: Path) -> None:
    rubric_rows = [
        RubricBand(
            question_no=2,
            max_marks=30,
            band="Excellent",
            marks_range="26-30",
            descriptor="Correct in-place reverse with edge cases.",
        )
    ]

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("code questions must not call the model")

    draft = assess_blind_answer(
        BlindAnswer(
            token="blind-token",
            question_no=2,
            answer_text=IN_PLACE_REVERSE,
            status="answered",
        ),
        rubric_rows,
        ask_fn=fail_if_called,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert draft.status == "draft"
    assert draft.band == "Excellent"
    assert assessment_store.answer_count(tmp_path / "assessment.sqlite3") == 0


def test_stack_complexity_must_match_q4_claim() -> None:
    assert (
        space_claim_mismatch("Space complexity is O(1).", STACK_BALANCED)
        == "space claim does not match the implementation; expected O(n)"
    )
    assert space_claim_mismatch("Space complexity is O(n).", STACK_BALANCED) is None


def test_named_q1_factual_errors_are_detected() -> None:
    errors = q1_factual_errors(
        "Index access in a linked list is O(1). "
        "Array front insertion is O(1). Linked lists use less memory."
    )

    assert len(errors) == 3


def test_q1_error_caps_model_band_at_partial(tmp_path: Path) -> None:
    answer_text = "Index access in a linked list is O(1)."

    def answer_q1(prompt, schema, system=None):
        return schema(
            band="Good",
            evidence_quote="Index access in a linked list is O(1).",
            reason="Correct on all three points.",
            confidence=0.9,
        )

    db_path = tmp_path / "assessment.sqlite3"
    draft = assess_blind_answer(
        BlindAnswer(
            token="q1-token",
            question_no=1,
            answer_text=answer_text,
            status="answered",
        ),
        [
            RubricBand(1, 20, "Good", "11-16", "Mostly correct."),
            RubricBand(1, 20, "Partial", "5-10", "Factual error."),
        ],
        ask_fn=answer_q1,
        assessment_db_path=db_path,
    )

    assert draft.band == "Partial"
    expected_reason = (
        "Deterministic factual checks: linked-list index access claimed O(1)"
    )
    assert draft.reason.startswith(expected_reason)
    assert "correct on all three points" not in draft.reason.casefold()
    assert get_band_drafts("q1-token", db_path)[0].reason == draft.reason


def test_q4_space_mismatch_forces_professor_review(tmp_path: Path) -> None:
    q4_answer = BlindAnswer(
        token="q4-token",
        question_no=4,
        answer_text="Time is O(n). Space is O(1). A stack helps undo.",
        status="answered",
    )
    rubric_rows = [
        RubricBand(4, 20, "Good", "14-15", "Mostly correct explanation.")
    ]

    def answer_q4(prompt, schema, system=None):
        assert schema is BandAssessmentOutput
        return schema(
            band="Good",
            evidence_quote="Space is O(1).",
            reason="The answer gives a space bound.",
            confidence=0.9,
        )

    draft = assess_blind_answer(
        q4_answer,
        rubric_rows,
        related_code_answer=STACK_BALANCED,
        ask_fn=answer_q4,
        assessment_db_path=tmp_path / "assessment.sqlite3",
    )

    assert draft.status == "professor_to_check"
    assert draft.suggested_marks is None
    assert "expected O(n)" in draft.reason
