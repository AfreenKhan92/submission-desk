"""Run the full sample pipeline, including bounded draft assessment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_desk.orchestrator import run_pipeline


def main() -> int:
    """Run all eligible submissions or the requested number of assessments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=ROOT / "data" / "sample",
        help="directory containing assignment.json and submission fixtures",
    )
    parser.add_argument(
        "--assess-limit",
        type=int,
        default=None,
        help="maximum exported submissions to assess (default: all)",
    )
    arguments = parser.parse_args()
    if arguments.assess_limit is not None and arguments.assess_limit < 0:
        parser.error("--assess-limit must be zero or a positive integer")
    run_pipeline(arguments.sample_dir, assess_limit=arguments.assess_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
