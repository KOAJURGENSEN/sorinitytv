#!/usr/bin/env python3
"""Repair WAV files with an unfinalized header (see sorinity.wavrepair).

    scripts/repair_wav.py raw_recordings/2026-11-10_19-00-00.wav.part
    scripts/repair_wav.py --all raw_recordings/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.wavrepair import repair_orphans, repair_wav  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="WAV/.part files, or a directory with --all")
    parser.add_argument("--all", action="store_true", help="repair every *.wav.part in the given directories")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for path in args.paths:
        if args.all:
            repair_orphans(path)
        else:
            result = repair_wav(path)
            print(f"{result.path}: {result.frames} frames ({result.duration_s:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
