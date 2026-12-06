"""Single-command cross-platform launcher for YubiGuard without manual PYTHONPATH setup."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    src_dir = str(Path(__file__).resolve().parent / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from yubi_guard.__main__ import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
