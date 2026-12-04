"""CLI runner for reproducible YubiGuard throughput and latency benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yubi_guard.benchmark import run_benchmark_suite  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YubiGuard synthetic workload benchmark.")
    parser.add_argument(
        "--calls",
        type=int,
        default=10000,
        help="Number of synthetic calls for pure engine mode (e.g., 100000).",
    )
    parser.add_argument(
        "--ingest-calls",
        type=int,
        default=2000,
        help="Number of synthetic calls for SQLite ingestion mode.",
    )
    parser.add_argument(
        "--mode",
        choices=["engine", "ingest", "both"],
        default="both",
        help="Benchmark mode to run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="SQLite transaction batch commit size for ingest mode.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    args = parser.parse_args()

    report = run_benchmark_suite(
        engine_calls=args.calls,
        ingest_calls=args.ingest_calls,
        mode=args.mode,
        batch_commit_size=args.batch_size,
    )
    formatted = json.dumps(report, indent=2)
    print(formatted)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
