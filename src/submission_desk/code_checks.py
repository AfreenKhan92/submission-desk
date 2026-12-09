"""Bounded deterministic checks for the assignment's code answers."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

MAX_SOURCE_CHARS = 32_000
MEMORY_LIMIT_BYTES = 256 * 1024 * 1024
ALLOWED_IMPORTS = frozenset({"collections", "math", "typing"})
SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "classmethod",
    "dict",
    "enumerate",
    "Exception",
    "float",
    "int",
    "isinstance",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "object",
    "print",
    "property",
    "range",
    "reversed",
    "set",
    "slice",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "ValueError",
    "zip",
)


@dataclass(frozen=True)
class CodeCheckResult:
    defined: bool
    parses: bool
    timed_out: bool
    exception: str | None
    all_tests_pass: bool | None
    failed_cases: tuple[str, ...]
    in_place: bool | None
    uses_stack: bool | None
    suggested_band: str
    status: str
    reason: str


def _strip_fences(answer_text: str) -> str:
    return re.sub(r"```(?:python|py)?\s*|```", "", answer_text, flags=re.IGNORECASE)


def _function_node(module: ast.Module, function_name: str) -> ast.FunctionDef | None:
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return node
    return None


def _imports_are_allowed(module: ast.Module) -> bool:
    return all(
        name.name.split(".", 1)[0] in ALLOWED_IMPORTS
        for node in ast.walk(module)
        if isinstance(node, ast.Import)
        for name in node.names
    ) and all(
        (node.module or "").split(".", 1)[0] in ALLOWED_IMPORTS
        for node in ast.walk(module)
        if isinstance(node, ast.ImportFrom)
    )


def _has_unsafe_dunder_access(module: ast.Module) -> bool:
    return any(
        node.attr.startswith("__") and node.attr != "__init__"
        for node in ast.walk(module)
        if isinstance(node, ast.Attribute)
    )


def _uses_stack(function: ast.FunctionDef | None) -> bool:
    if function is None:
        return False
    list_variables: set[str] = set()
    appended: set[str] = set()
    popped: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if isinstance(value, ast.List) or (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "list"
            ):
                list_variables.update(
                    target.id for target in targets if isinstance(target, ast.Name)
                )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                if node.func.attr == "append":
                    appended.add(node.func.value.id)
                elif node.func.attr == "pop":
                    popped.add(node.func.value.id)
    return bool(list_variables & appended & popped)


def inspect_answer_code(
    answer_text: str, function_name: str
) -> tuple[ast.Module | None, str | None, bool, bool]:
    """Parse answer code, retaining only top-level declarations and imports."""
    source = _strip_fences(answer_text)
    if len(source) > MAX_SOURCE_CHARS:
        return None, "answer code exceeds the analysis size limit", False, False
    try:
        parsed = ast.parse(source)
    except SyntaxError as error:
        return None, f"syntax error: {error.msg} at line {error.lineno}", False, False
    function = _function_node(parsed, function_name)
    declarations = [
        node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
    ]
    module = ast.Module(body=declarations, type_ignores=[])
    if not _imports_are_allowed(module):
        return module, "unsupported import; only collections, math, and typing are allowed", function is not None, False
    if _has_unsafe_dunder_access(module):
        return module, "unsupported dunder attribute access", function is not None, False
    return module, None, function is not None, True


def _uses_counter_only(function: ast.FunctionDef | None) -> bool:
    if function is None:
        return False
    return any(
        isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and isinstance(node.op, (ast.Add, ast.Sub))
        for node in ast.walk(function)
    )


_WORKER = r"""
import builtins
import contextlib
import io
import json
import sys

payload = json.loads(sys.stdin.read())
safe_modules = {
    name: builtins.__import__(name)
    for name in ("collections", "math", "typing")
}

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    module_name = name.split(".", 1)[0]
    if level or module_name not in safe_modules:
        raise ImportError("import not permitted")
    return safe_modules[module_name]

safe_builtins = {name: getattr(builtins, name) for name in payload["builtins"]}
safe_builtins["__build_class__"] = builtins.__build_class__
safe_builtins["__import__"] = safe_import
namespace = {
    "__builtins__": safe_builtins,
    "__name__": "student_submission",
}

class FallbackNode:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next

class NullOutput:
    def write(self, text):
        return len(text)
    def flush(self):
        return None

result = {
    "defined": False,
    "all_tests_pass": False,
    "failed_cases": [],
    "in_place": None,
    "uses_stack": False,
    "exception": None,
}
try:
    with contextlib.redirect_stdout(NullOutput()):
        exec(compile(payload["source"], "<student-answer>", "exec"), namespace, namespace)
        function = namespace.get(payload["function_name"])
        result["defined"] = callable(function)
        result["uses_stack"] = payload["uses_stack"]
        if not callable(function):
            result["failed_cases"].append("function_not_defined")
        elif payload["question_no"] == 2:
            cases = [("empty", []), ("single", [1]), ("three", [1, 2, 3])]
            passed = True
            for case_name, values in cases:
                nodes = [namespace.get("Node", FallbackNode)(value) for value in values]
                for index, node in enumerate(nodes[:-1]):
                    node.next = nodes[index + 1]
                try:
                    result_head = function(nodes[0] if nodes else None)
                    actual = []
                    visited = set()
                    current = result_head
                    while current is not None and len(actual) <= len(values):
                        if id(current) in visited:
                            raise RuntimeError("cycle in returned list")
                        visited.add(id(current))
                        actual.append(current.value)
                        current = current.next
                    expected = list(reversed(values))
                    if actual != expected:
                        raise AssertionError("values differ")
                    if current is not None:
                        raise AssertionError("returned list did not terminate")
                    if case_name == "three":
                        result["in_place"] = {id(node) for node in nodes} == visited
                except Exception as error:
                    passed = False
                    result["failed_cases"].append(case_name)
                    result["exception"] = type(error).__name__ + ": " + str(error)
            result["all_tests_pass"] = passed and len(result["failed_cases"]) == 0
        else:
            cases = [
                ("empty", "", True),
                ("all_types", "()[]{}", True),
                ("nested", "{[()]}", True),
                ("wrong_nesting", "([)]", False),
                ("empty_closer", ")", False),
                ("unclosed", "((", False),
                ("wrong_closer", "}{", False),
                ("text_around", "a(b)c", True),
            ]
            passed = True
            for case_name, text, expected in cases:
                try:
                    if function(text) is not expected:
                        raise AssertionError("result differs")
                except Exception as error:
                    passed = False
                    result["failed_cases"].append(case_name)
                    result["exception"] = type(error).__name__ + ": " + str(error)
            result["all_tests_pass"] = passed and len(result["failed_cases"]) == 0
except Exception as error:
    result["exception"] = type(error).__name__ + ": " + str(error)
    if not result["failed_cases"]:
        result["failed_cases"].append("execution")
sys.stdout.write(json.dumps(result))
"""


def _attach_windows_job(process: subprocess.Popen[str]) -> Any:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
    limits = ExtendedLimitInformation()
    limits.BasicLimitInformation.LimitFlags = 0x0002 | 0x0008 | 0x0100 | 0x0200 | 0x2000
    limits.BasicLimitInformation.PerProcessUserTimeLimit = 20_000_000
    limits.BasicLimitInformation.ActiveProcessLimit = 1
    limits.ProcessMemoryLimit = MEMORY_LIMIT_BYTES
    limits.JobMemoryLimit = MEMORY_LIMIT_BYTES
    if not kernel32.SetInformationJobObject(
        job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        kernel32.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
    if not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(process._handle)):
        kernel32.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
    return job


def _posix_limits() -> None:
    try:
        import resource
    except ImportError:
        return

    limits = (
        ("RLIMIT_CPU", 2),
        ("RLIMIT_AS", MEMORY_LIMIT_BYTES),
        ("RLIMIT_NOFILE", 16),
    )
    for name, value in limits:
        limit = getattr(resource, name, None)
        if limit is not None:
            resource.setrlimit(limit, (value, value))


def _run_isolated(
    source: str, question_no: int, function_name: str, uses_stack: bool
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "source": source,
            "question_no": question_no,
            "function_name": function_name,
            "uses_stack": uses_stack,
            "builtins": SAFE_BUILTINS,
        }
    )
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_posix_limits if sys.platform != "win32" else None,
            creationflags=(
                subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            ),
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "defined": False,
            "all_tests_pass": False,
            "failed_cases": ["worker_start"],
            "in_place": None,
            "uses_stack": uses_stack,
            "exception": f"isolated worker could not start: {error}",
            "timed_out": False,
        }
    job = None
    try:
        job = _attach_windows_job(process)
        stdout, _stderr = process.communicate(payload, timeout=2.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return {
            "defined": True,
            "all_tests_pass": False,
            "failed_cases": ["timeout"],
            "in_place": None,
            "uses_stack": uses_stack,
            "exception": "execution timed out after 2 seconds",
            "timed_out": True,
        }
    except OSError as error:
        process.kill()
        process.communicate()
        return {
            "defined": True,
            "all_tests_pass": False,
            "failed_cases": ["sandbox_setup"],
            "in_place": None,
            "uses_stack": uses_stack,
            "exception": f"process limits could not be enforced: {error}",
            "timed_out": False,
        }
    finally:
        if job is not None:
            if sys.platform == "win32":
                import ctypes

                ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        result = {
            "defined": False,
            "all_tests_pass": False,
            "failed_cases": ["worker_output"],
            "in_place": None,
            "uses_stack": uses_stack,
            "exception": f"isolated worker exited with code {process.returncode}",
        }
    result["timed_out"] = False
    return result


def _select_band(
    question_no: int, result: dict[str, Any], uses_stack: bool
) -> str:
    if not result["defined"]:
        return "Poor"
    if result["timed_out"]:
        return "Partial"
    if result["all_tests_pass"]:
        if question_no == 2:
            return "Excellent" if result["in_place"] else "Good"
        return "Excellent" if uses_stack else "Partial"
    if result["exception"] and not result["failed_cases"]:
        return "Poor"
    return "Partial"


def check_code_answer(answer_text: str, question_no: int) -> CodeCheckResult:
    """Run the assignment's hidden code checks in a bounded isolated process."""
    function_name = "reverse_list" if question_no == 2 else "is_balanced"
    module, parse_error, defined, safe = inspect_answer_code(answer_text, function_name)
    if module is None:
        return CodeCheckResult(
            defined=False,
            parses=False,
            timed_out=False,
            exception=parse_error,
            all_tests_pass=None,
            failed_cases=(),
            in_place=None,
            uses_stack=None,
            suggested_band="unclear",
            status="professor_to_check",
            reason=parse_error or "answer could not be parsed",
        )
    function = _function_node(module, function_name)
    uses_stack = _uses_stack(function)
    if not safe:
        return CodeCheckResult(
            defined=defined,
            parses=True,
            timed_out=False,
            exception=parse_error,
            all_tests_pass=None,
            failed_cases=(),
            in_place=None,
            uses_stack=uses_stack if question_no == 3 else None,
            suggested_band="unclear",
            status="professor_to_check",
            reason=parse_error or "answer could not be run safely",
        )

    result = _run_isolated(
        ast.unparse(module), question_no, function_name, uses_stack
    )
    band = _select_band(question_no, result, uses_stack)
    status = "draft" if band == "Excellent" and result["all_tests_pass"] else "professor_to_check"
    facts = {
        "defined": result["defined"],
        "parses": True,
        "timed_out": result["timed_out"],
        "exception": result["exception"],
        "all_tests_pass": result["all_tests_pass"],
        "failed_cases": tuple(result["failed_cases"]),
        "in_place": result["in_place"] if question_no == 2 else None,
        "uses_stack": result["uses_stack"] if question_no == 3 else None,
    }
    return CodeCheckResult(
        **facts,
        suggested_band=band,
        status=status,
        reason=json.dumps(facts, sort_keys=True),
    )


def space_claim_mismatch(answer_text: str, code_answer: str) -> str | None:
    """Compare a Q4 space claim with the static implementation class in Q3."""
    module, parse_error, _defined, safe = inspect_answer_code(
        code_answer, "is_balanced"
    )
    if module is None or not safe:
        return f"cannot verify space claim from Q3 code: {parse_error or 'unsafe code'}"
    function = _function_node(module, "is_balanced")
    if function is None:
        return "cannot verify space claim: is_balanced is not defined"
    if _uses_stack(function):
        expected = "O(n)"
    elif _uses_counter_only(function):
        expected = "O(1)"
    else:
        return "cannot derive is_balanced space class from Q3 code"
    space_statements = re.findall(
        r"\bspace(?:\s+complexity)?\b([^.!?\n]{0,100})",
        answer_text,
        re.IGNORECASE,
    )
    claims = [
        claim
        for statement in space_statements
        for claim in re.findall(
            r"O\s*\(\s*n\s*\)|O\s*\(\s*1\s*\)", statement, re.IGNORECASE
        )
    ]
    normalized_claims = {re.sub(r"\s+", "", claim).casefold() for claim in claims}
    if expected.casefold() not in normalized_claims:
        return f"space claim does not match the implementation; expected {expected}"
    return None


def q1_factual_errors(answer_text: str) -> tuple[str, ...]:
    """Find the three factual-error patterns explicitly named by the rubric."""
    errors: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", answer_text.casefold())
    for sentence in sentences:
        compact = re.sub(r"\s+", " ", sentence)
        positive_complexity_claim = re.sub(
            r"\b(?:not|never|isn't|is\s+not)\s+o\s*\(\s*1\s*\)",
            "",
            compact,
        )
        has_constant_time = bool(
            re.search(r"\bo\s*\(\s*1\s*\)", positive_complexity_claim)
        )
        if (
            has_constant_time
            and re.search(r"linked[\s-]*list", compact)
            and re.search(r"(?:index|access)", compact)
        ):
            errors.append("linked-list index access claimed O(1)")
        if (
            has_constant_time
            and re.search(r"\barray\b", compact)
            and re.search(r"(?:front|insert)", compact)
            and not re.search(r"\bshift(?:ing)?\b", compact)
        ):
            errors.append("array front insertion claimed O(1) without a shift")
        if (
            re.search(r"linked[\s-]*list", compact)
            and re.search(
                r"(?:less\s+memory|(?:use|take|require|need|consume)\s+less\s+memory)",
                compact,
            )
            and not re.search(
                r"(?:not|doesn't|does\s+not|do\s+not|isn't|is\s+not)\s+"
                r"(?:(?:use|take|require|need|consume)\s+)?less\s+memory",
                compact,
            )
        ):
            errors.append("linked lists claimed to use less memory")
    return tuple(dict.fromkeys(errors))
