#!/usr/bin/env python3
"""Collect exported Audacity label tracks into the JSONL label store.

    scripts/ingest_labels.py                                  # training_data/ -> labels/labels.jsonl
    scripts/ingest_labels.py training_data labels/labels.jsonl
    scripts/ingest_labels.py raw_recordings labels/labels.jsonl   # labels beside the WAVs

Given a ``training_data/`` folder, reads ``labels/<genre>/<segment>_labels.txt``
and groups each segment by that genre -- the same files and the same rules the
mn10+GRU notebook uses, so both models train on identical labels. A point
marker there is a stray click and is skipped (with a warning), as the notebook
does; an empty file means the hour was reviewed and has no ads.

Given a recorder directory, picks up ``<segment>.txt`` beside each WAV -- the
name Audacity's ``File > Export > Export Labels`` defaults to -- with channels
from the program log, and point labels are errors.

Files named ``*.proposed.txt`` are ignored either way: those are this repo's
own unsupervised guesses, and training on them would measure nothing but the
proposer.

Rejects rather than repairs: an overlap, an unknown label name or a label for
audio that is not there stops the ingest with the offending file, because a
silently-misparsed label file is the one error that cannot be detected
downstream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.dataset import training_data  # noqa: E402
from sorinity.dataset.index import load_segments, resolve_channels  # noqa: E402
from sorinity.dataset.labels import LabelError, read_audacity, write_labels  # noqa: E402


def _training_data_sources(root: Path) -> tuple[dict[str, str | None], list[tuple[Path, str]], bool]:
    """``(group by stem, [(label path, stem)], ignore_points)`` for training_data/."""
    entries = training_data.label_index(root)
    groups = {s.stem: entries[s.stem].genre if s.stem in entries else None
              for s in load_segments(training_data.recording_dir(root))}
    return groups, [(e.path, e.stem) for e in entries.values()], True


def _recorder_sources(
    directory: Path, pattern: str, strip: str, history: Path
) -> tuple[dict[str, str | None], list[tuple[Path, str]], bool]:
    groups = {
        s.stem: s.channel
        for s in resolve_channels(
            load_segments(directory), history=history if history.exists() else None
        )
    }
    sources = []
    for path in sorted(directory.glob(pattern)):
        if path.name.endswith(".proposed.txt"):
            continue
        # Audacity's export dialog appends a suffix by default; the stem has
        # to match the segment exactly or the labels attach to nothing.
        stem = path.stem[: -len(strip)] if strip and path.stem.endswith(strip) else path.stem
        sources.append((path, stem))
    return groups, sources, False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", nargs="?", default="training_data", type=Path)
    parser.add_argument("out", nargs="?", default="labels/labels.jsonl", type=Path)
    parser.add_argument("--history", type=Path, default=Path("11 11 10 00 History Channel.txt"),
                        help="program log; recorder directories only")
    parser.add_argument("--glob", default="*.txt",
                        help="label files to collect; recorder directories only")
    parser.add_argument(
        "--strip", default="_labels",
        help="suffix to drop from a label filename to recover the segment stem",
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"no such directory: {args.directory}")
        return 2

    if training_data.is_training_data(args.directory):
        try:
            groups, sources, ignore_points = _training_data_sources(args.directory)
        except ValueError as exc:
            print(f"  ! {exc}")
            return 1
        kind = "genre"
    else:
        groups, sources, ignore_points = _recorder_sources(
            args.directory, args.glob, args.strip, args.history
        )
        kind = "channel"

    collected = {}
    failures = 0
    for path, stem in sources:
        try:
            label_file = read_audacity(path, ignore_points=ignore_points)
        except LabelError as exc:
            print(f"  ! {exc}")
            failures += 1
            continue
        label_file.segment = stem
        if stem not in groups:
            print(f"  ! {path.name}: no finished segment named {stem!r} in {args.directory}")
            # training_data/ is curated, so a label without its audio is a
            # broken copy; beside the recorder it is just a segment not here.
            failures += kind == "genre"
            continue
        if label_file.ignored_points:
            print(f"  ~ {path.parent.name}/{path.name}: skipped point label(s) at line(s) "
                  f"{', '.join(map(str, label_file.ignored_points))}")
        label_file.channel = groups[stem]
        if label_file.channel is None:
            print(f"  ? {stem}: no {kind}")
        collected[stem] = label_file
        reviewed = (
            f"swept {sum(b - a for a, b in label_file.swept) / 60:.0f} min"
            if label_file.swept
            else "whole file reviewed"
        )
        print(
            f"  + {stem}  [{label_file.channel}]  "
            f"{len(label_file.intervals):2d} break(s), {label_file.ad_seconds / 60:5.1f} min ad, "
            f"{reviewed}"
        )

    if failures:
        print(f"\n{failures} file(s) rejected; fix them and re-run (nothing was written)")
        return 1
    if not collected:
        print(f"no label files found in {args.directory}")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_labels(args.out, collected)
    total = sum(f.ad_seconds for f in collected.values()) / 60
    print(f"\nwrote {args.out}: {len(collected)} segment(s), {total:.1f} min of labelled ad")
    print(f"  {kind}s: {sorted({f.channel for f in collected.values() if f.channel})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
