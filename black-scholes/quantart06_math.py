#!/usr/bin/env python3
"""Entry point named by the QuantArt 06 brief: ``python3 quantart06_math.py --check``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qa06.math import run_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="QuantArt 06 mathematical checks")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run the numerical checks and exit non-zero on a failure",
    )
    args = parser.parse_args()
    if not args.check:
        parser.print_help()
        return 0
    results = run_checks()
    return 1 if any(not ok for _, ok, _ in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
