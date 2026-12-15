#!/usr/bin/env python3
"""Extract features from a recordings directory.

    scripts/features.py                                  # training_data/ -> work/features/
    scripts/features.py training_data work/features --jobs 12
    scripts/features.py raw_recordings work/features     # straight off the recorder

Given a ``training_data/`` folder (``recording/`` + ``labels/<genre>/``), the
FLACs are decoded block by block as they are read -- nothing is unpacked to
disk -- and each segment is grouped by its label folder's genre. Given a plain
recorder directory of WAVs, channels come from the program log instead.

Pure numpy, so this runs identically on the laptop and on the Jetson -- which
matters, because the audio lives on the Jetson and the features are ~2000x
smaller than the WAVs they come from.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.dataset import training_data  # noqa: E402
from sorinity.features.extract import ExtractConfig, extract_directory  # noqa: E402
from sorinity.features.stft import FrameSpec  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", nargs="?", default="training_data", type=Path)
    parser.add_argument("out_dir", nargs="?", default="work/features", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel runs")
    parser.add_argument("--skip-existing", action="store_true",
                        help="leave already-extracted segments alone")
    parser.add_argument("--step-s", type=float, default=FrameSpec().step_s)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("11 11 10 00 History Channel.txt"),
        help="program log; only used for a recorder directory, not training_data/",
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"no such directory: {args.directory}")
        return 2

    cfg = ExtractConfig(spec=FrameSpec(step_s=args.step_s), n_mels=args.n_mels)
    history, groups, audio_dir = None, None, args.directory
    if training_data.is_training_data(args.directory):
        audio_dir = training_data.recording_dir(args.directory)
        groups = training_data.genres(args.directory)
        print(f"training_data layout: {len(groups)} labelled segment(s), grouped by genre "
              f"{sorted(set(groups.values()))}")
    else:
        history = args.history if args.history and args.history.exists() else None
        if history is None:
            print("! no program log: channels will be None, so grouped splits cannot work")

    started = time.perf_counter()
    written = extract_directory(
        audio_dir, args.out_dir, cfg, history=history, groups=groups, jobs=args.jobs,
        skip_existing=args.skip_existing,
    )
    elapsed = time.perf_counter() - started

    if not written:
        print("nothing to extract")
        return 1

    hours = len(written)  # one segment is one hour in production
    print(f"\n{len(written)} segment(s) -> {args.out_dir} in {elapsed:.1f}s")
    print(f"  {sum(p.stat().st_size for p in written) / 1024**2:.1f} MiB of features")
    print(f"  ~{hours * 3600 / max(elapsed, 1e-9):.0f}x realtime")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
