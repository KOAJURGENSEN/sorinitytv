#!/usr/bin/env python3
"""Summarize a recordings directory: coverage, fabrication, drift, disk headroom.

    scripts/health.py                    # defaults to raw_recordings/
    scripts/health.py /path/to/dir --days 3

Exits non-zero if anything looks wrong, so it can be used as a cron check.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

BYTES_PER_HOUR = 3600 * 32000 * 2
WARN_FABRICATED = 0.001  # 0.1% of a segment fabricated is worth knowing about


def load(directory: Path) -> list[dict]:
    cards = []
    for path in sorted(directory.glob("*.json")):
        try:
            card = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"  ! unreadable sidecar: {path.name}")
            continue
        card["_path"] = path
        cards.append(card)
    return cards


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default="raw_recordings", type=Path)
    parser.add_argument("--days", type=float, help="only consider segments newer than this")
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"no such directory: {args.directory}")
        return 2

    cards = load(args.directory)
    if args.days:
        cutoff = datetime.now().astimezone() - timedelta(days=args.days)
        cards = [c for c in cards if c.get("start_local", "") and
                 datetime.fromisoformat(c["start_local"]) >= cutoff]

    problems = []
    orphans = list(args.directory.glob("*.wav.part"))
    # A .part belonging to the live segment is normal; older ones are not.
    stale_orphans = sorted(orphans, key=lambda p: p.stat().st_mtime)[:-1] if orphans else []

    print(f"{args.directory}  —  {len(cards)} segment(s)")
    if not cards:
        print("  (nothing recorded yet)")
    else:
        frames = sum(c.get("frames", 0) for c in cards)
        hours = frames / 32000 / 3600
        first = min(c.get("start_local", "") for c in cards)
        last = max(c.get("start_local", "") for c in cards)
        print(f"  coverage      {hours:.2f} h of audio")
        print(f"  span          {first[:19]}  ->  {last[:19]}")

        sessions = {c.get("session_id") for c in cards}
        breaks = sum(1 for c in cards if not c.get("contiguous_with_previous", False))
        print(f"  sessions      {len(sessions)}  ({breaks} contiguity break(s) — do not join across these)")

        incomplete = [c for c in cards if not c.get("complete", False)]
        repaired = [c for c in cards if c.get("repaired", False)]
        print(f"  incomplete    {len(incomplete)}  (repaired: {len(repaired)})")

        fab = [(c.get("fabricated_ratio") or 0.0, c) for c in cards]
        worst, worst_card = max(fab, key=lambda t: t[0])
        total_fab = sum(c.get("fabricated_frames") or 0 for c in cards)
        print(f"  fabricated    {total_fab / max(frames, 1) * 100:.4f}% overall, "
              f"worst segment {worst * 100:.4f}% ({worst_card.get('file', '?')})")
        if worst > WARN_FABRICATED:
            problems.append(
                f"{worst_card.get('file')} is {worst*100:.2f}% fabricated silence — "
                f"check capture settings against `arecord` on the same device"
            )

        drifts = [c["drift_ppm"] for c in cards if c.get("drift_ppm") is not None]
        if drifts:
            print(f"  drift         {min(drifts):+.1f} .. {max(drifts):+.1f} ppm "
                  f"(reported, never corrected for)")

        # Infer the expected segment length rather than assuming one hour, so
        # this is also useful against short test runs.
        full = [c.get("frames", 0) for c in cards
                if c.get("complete") and not c.get("aligned_to_hour")]
        if full:
            expected = Counter(full).most_common(1)[0][0]
            odd = [c for c in cards if c.get("complete")
                   and not c.get("aligned_to_hour") and c.get("frames") != expected]
            print(f"  segment size  {expected} frames ({expected / 32000:.0f}s) "
                  f"on {full.count(expected)}/{len(full)} complete segment(s)")
            if odd:
                problems.append(
                    f"{len(odd)} complete segment(s) are not {expected} frames: "
                    + ", ".join(f"{c.get('file')}={c.get('frames')}" for c in odd[:3])
                )

    free = shutil.disk_usage(args.directory).free
    print(f"  disk free     {free / 1024**3:.1f} GiB  "
          f"(~{free / BYTES_PER_HOUR / 24:.1f} days at 32 kHz mono)")
    if free < 11 * 1024**3:
        problems.append(f"only {free/1024**3:.1f} GiB free; the recorder stops below --min-free-gb")

    if stale_orphans:
        problems.append(
            f"{len(stale_orphans)} stale .part file(s) from a hard kill: "
            f"run scripts/repair_wav.py --all {args.directory}"
        )

    if problems:
        print("\nproblems:")
        for problem in problems:
            print(f"  ! {problem}")
        return 1
    print("\nall good")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
