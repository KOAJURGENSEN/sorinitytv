#!/usr/bin/env python3
"""Collect exported Audacity label tracks into the JSONL label store.

    scripts/ingest_labels.py raw_recordings labels/labels.jsonl

Picks up `<segment>.txt` beside each WAV -- the name Audacity's
`File > Export > Export Labels` defaults to. Files named `*.proposed.txt` are
ignored: those are this repo's own unsupervised guesses, and training on them
would measure nothing but the proposer.

Rejects rather than repairs: a point label, an overlap or an unknown label name
stops the ingest with the offending line, because a silently-misparsed label
file is the one error that cannot be detected downstream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.dataset.index import load_segments, resolve_channels  # noqa: E402
from sorinity.dataset.labels import LabelError, read_audacity, write_labels  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", nargs="?", default="raw_recordings", type=Path)
    parser.add_argument("out", nargs="?", default="labels/labels.jsonl", type=Path)
    parser.add_argument("--history", type=Path, default=Path("11 11 10 00 History Channel.txt"))
    parser.add_argument("--glob", default="*.txt", help="label files to collect")
    parser.add_argument(
        "--strip", default="_labels",
        help="suffix to drop from a label filename to recover the segment stem",
    )
    args = parser.parse_args()

    channels = {
        s.wav.stem: s.channel
        for s in resolve_channels(
            load_segments(args.directory),
            history=args.history if args.history.exists() else None,
        )
    }

    collected = {}
    failures = 0
    for path in sorted(args.directory.glob(args.glob)):
        if path.name.endswith(".proposed.txt"):
            continue
        try:
            label_file = read_audacity(path)
            # Audacity's export dialog appends a suffix by default; the stem has
            # to match the segment exactly or the labels attach to nothing.
            if args.strip and label_file.segment.endswith(args.strip):
                label_file.segment = label_file.segment[: -len(args.strip)]
            if label_file.segment not in channels:
                print(f"  ! {path.name}: no segment named {label_file.segment!r} "
                      f"in {args.directory} -- skipped")
                continue
        except LabelError as exc:
            print(f"  ! {exc}")
            failures += 1
            continue
        label_file.channel = channels.get(label_file.segment)
        if label_file.channel is None:
            print(f"  ? {label_file.segment}: no channel from the program log")
        collected[label_file.segment] = label_file
        reviewed = (
            f"swept {sum(b - a for a, b in label_file.swept) / 60:.0f} min"
            if label_file.swept
            else "whole file reviewed"
        )
        print(
            f"  + {label_file.segment}  [{label_file.channel}]  "
            f"{len(label_file.intervals):2d} break(s), {label_file.ad_seconds / 60:5.1f} min ad, "
            f"{reviewed}"
        )

    if failures:
        print(f"\n{failures} file(s) rejected; fix them and re-run (nothing was written)")
        return 1
    if not collected:
        print(f"no label files matching {args.glob} in {args.directory}")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_labels(args.out, collected)
    total = sum(f.ad_seconds for f in collected.values()) / 60
    print(f"\nwrote {args.out}: {len(collected)} segment(s), {total:.1f} min of labelled ad")
    print(f"  channels: {sorted({f.channel for f in collected.values() if f.channel})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
