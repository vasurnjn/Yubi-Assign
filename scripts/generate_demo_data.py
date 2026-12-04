"""Populate a local SQLite database or export synthetic demo calls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yubi_guard.database import Database  # noqa: E402
from yubi_guard.ingestion import IngestionService  # noqa: E402
from yubi_guard.synthetic_data import get_demo_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and ingest synthetic YubiGuard demo data.")
    parser.add_argument("--db-path", default=None, help="Target SQLite DB path")
    parser.add_argument("--export-json", type=Path, default=None, help="Optional JSON file export path")
    args = parser.parse_args()

    calls = get_demo_dataset()
    if args.export_json:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(
            json.dumps([c.model_dump(mode="json") for c in calls], indent=2),
            encoding="utf-8",
        )
        print(f"Exported {len(calls)} synthetic demo calls to {args.export_json}")

    db = Database(args.db_path)
    service = IngestionService(db=db)
    summary = service.ingest_batch(calls)
    print(
        f"Demo ingestion complete: total={summary.total}, succeeded={summary.succeeded}, "
        f"duplicates={summary.duplicates}, failed={summary.failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
