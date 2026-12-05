"""Run the real triage model over M1-M5 and compare against draft expected_triage.json."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.build_cs201_runtime import build as build_cs201_runtime
from submission_desk.triage_agent import triage_messages


def main() -> int:
    """Build runtime messages, run real-model triage, and print results."""
    pack_dir = ROOT / "data" / "cs201"
    runtime_dir = ROOT / "data" / "runtime" / "cs201"
    truth_path = ROOT / "data" / "cs201_truth" / "expected_triage.json"

    build_cs201_runtime(pack_dir, runtime_dir)
    expected_doc = json.loads(truth_path.read_text(encoding="utf-8"))
    expected_by_id = {m["message_id"]: m for m in expected_doc["messages"]}

    with tempfile.TemporaryDirectory(prefix="sd-grade-triage-") as tmp:
        tmp_dir = Path(tmp)
        results = triage_messages(
            runtime_dir / "messages.json",
            cache_db_path=tmp_dir / "cache.sqlite3",
            review_db_path=tmp_dir / "review.sqlite3",
            audit_db_path=tmp_dir / "audit.sqlite3",
            identity_db_path=tmp_dir / "identity.sqlite3",
        )

    print(
        "\n| message_id | category | student | until | quote_ok | confidence | status | expected |"
    )
    print("|---|---|---|---|---|---|---|---|")
    correct = 0
    total = len(results)
    for item in results:
        val = item.step.value
        cat = item.effective_category or (val.category if val else None)
        student = val.student_name_as_written if val else None
        until_str = item.parsed_until.isoformat() if item.parsed_until else (val.until_text if val else None)
        conf = f"{val.confidence:.2f}" if val else "-"
        exp_cat = expected_by_id[item.message_id]["category"]
        matched = cat == exp_cat
        if matched:
            correct += 1
        print(
            f"| `{item.message_id}` | `{cat}` | `{student}` | `{until_str}` | "
            f"`{item.quote_ok}` | `{conf}` | `{item.step.status}` | `{exp_cat}` ({'MATCH' if matched else 'MISMATCH'}) |"
        )

    print(f"\nTriage category accuracy: {correct}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
