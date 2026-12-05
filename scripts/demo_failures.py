"""Demonstrate failure recovery and human routing using a scripted fake client."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk.agent_runtime import run_llm_step
from submission_desk.llm_client import LLMOutputError


class DemoDraft(BaseModel):
    """Minimal schema for failure-wrapper demonstrations."""

    quote: str
    confidence: float


def main() -> int:
    """Run (a) broken JSON -> repaired, (b) fabricated quote twice, (c) low confidence."""
    source_text = "I have granted Priya Mondal an extension until Monday 30 Nov, 23:59 IST."

    def quote_in_source(value: BaseModel) -> str | None:
        assert isinstance(value, DemoDraft)
        if value.quote not in source_text:
            return f"quote {value.quote!r} not found verbatim in source"
        return None

    with tempfile.TemporaryDirectory(prefix="sd-demo-failures-") as tmp:
        tmp_dir = Path(tmp)
        cache_db = tmp_dir / "cache.sqlite3"
        review_db = tmp_dir / "review.sqlite3"
        audit_db = tmp_dir / "audit.sqlite3"

        # (a) Broken JSON then repaired
        calls_a = 0

        def fake_broken_then_ok(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
            nonlocal calls_a
            calls_a += 1
            if calls_a == 1:
                raise LLMOutputError("broken JSON")
            return DemoDraft(quote="Monday 30 Nov, 23:59 IST", confidence=0.92)

        res_a = run_llm_step(
            "demo_triage",
            "Extract extension quote (case a)",
            DemoDraft,
            validators=[quote_in_source],
            min_confidence=0.7,
            subject_id="case-a",
            ask_fn=fake_broken_then_ok,
            cache_db_path=cache_db,
            review_db_path=review_db,
            audit_db_path=audit_db,
        )

        # (b) Fabricated quote rejected twice
        def fake_fabricated(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
            return DemoDraft(quote="extension granted until Friday", confidence=0.95)

        res_b = run_llm_step(
            "demo_triage",
            "Extract extension quote (case b)",
            DemoDraft,
            validators=[quote_in_source],
            min_confidence=0.7,
            subject_id="case-b",
            ask_fn=fake_fabricated,
            cache_db_path=cache_db,
            review_db_path=review_db,
            audit_db_path=audit_db,
        )

        # (c) Low confidence sent to queue with draft attached
        def fake_low_conf(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel:
            return DemoDraft(quote="Monday 30 Nov, 23:59 IST", confidence=0.45)

        res_c = run_llm_step(
            "demo_triage",
            "Extract extension quote (case c)",
            DemoDraft,
            validators=[quote_in_source],
            min_confidence=0.7,
            subject_id="case-c",
            ask_fn=fake_low_conf,
            cache_db_path=cache_db,
            review_db_path=review_db,
            audit_db_path=audit_db,
        )

        print("=== Failure Wrapper Trace ===")
        for label, res in (("a", res_a), ("b", res_b), ("c", res_c)):
            for line in res.trace:
                print(line)
            print(f"-> case ({label}) status={res.status} reason={res.reason} value={res.value}")

        with closing(sqlite3.connect(review_db)) as conn:
            queue_rows = conn.execute(
                "SELECT item_id, kind, reason FROM review_queue ORDER BY item_id"
            ).fetchall()
        print("\n=== Review Queue ===")
        for item_id, kind, reason in queue_rows:
            print(f"- {item_id} [{kind}]: {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
