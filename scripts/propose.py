#!/usr/bin/env python3
"""Propose candidate ad breaks, as Audacity-importable label tracks.

    scripts/propose.py work/features --out raw_recordings

Writes `<segment>.proposed.txt` beside each WAV. In Audacity:
`File > Import > Labels...`, then drag the region edges to where they actually
belong and delete the false ones.

This is unsupervised and uses no labels: commercials are mastered hot and
heavily limited, so inside a break the short-term loudness is higher while its
*variance* and the crest factor both fall. Scoring that contrast and decoding
it with the same minimum-duration Viterbi the real model uses yields spans of
plausible length rather than flicker.

IMPORTANT, methodologically: these proposals are derived from the same loudness
features the forest branch trains on. Rubber-stamping them would make the model
look accurate at reproducing *this script*, which measures nothing. Verify
every boundary. Better still, leave the held-out channel out of this entirely
and label it cold -- `--skip-channel` does that by default -- so the evaluation
set stays independent of the proposer.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.features.extract import SegmentFeatures  # noqa: E402
from sorinity.models.fuse import DurationPrior, decode  # noqa: E402


def _z(v: np.ndarray) -> np.ndarray:
    spread = v.std()
    return (v - v.mean()) / spread if spread > 1e-9 else np.zeros_like(v)


#: Pods, not spots. Proposing spot-length spans buries the human in 25
#: candidates an hour; a break is what actually needs marking.
POD_PRIOR = DurationPrior(ad_min_s=60.0, ad_mean_s=180.0,
                          content_min_s=120.0, content_mean_s=420.0)

#: US cable runs roughly 16-20 minutes of advertising per hour.
EXPECTED_AD_FRACTION = 0.30


def compression_score(
    features: SegmentFeatures, *, expected_ad_fraction: float = EXPECTED_AD_FRACTION
) -> np.ndarray:
    """P(ad)-ish in [0, 1] from the limiting signature alone.

    Louder, *flatter* and less peaky than programme audio -- each term is one
    of those three, with the flatness terms negated.

    The z-scores are per-file, which means the raw score is centred on the
    file's own median: thresholding it at 0.5 would flag half of every hour
    regardless of content. So it is shifted by its own
    ``1 - expected_ad_fraction`` quantile, putting the crossing point where the
    expected amount of advertising actually sits.
    """
    names = features.hand_names
    column = {name: features.hand[:, i] for i, name in enumerate(names)}

    loud = _z(column["energy_db_mean_20s"])
    flat = -_z(column["energy_db_std_20s"])
    peaky = -_z(column["crest_db_mean_20s"])
    score = (loud + flat + peaky) / 3.0
    score -= np.quantile(score, 1.0 - expected_ad_fraction)
    return 1.0 / (1.0 + np.exp(-3.0 * score))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("features", nargs="?", default="work/features", type=Path)
    parser.add_argument("--out", default="raw_recordings", type=Path)
    parser.add_argument(
        "--prior", type=float, default=EXPECTED_AD_FRACTION,
        help="expected ad fraction; sets where the score is thresholded",
    )
    parser.add_argument(
        "--skip-channel",
        default="Discovery Channel",
        help="channel to leave unproposed, so the holdout is labelled cold",
    )
    args = parser.parse_args()

    paths = sorted(Path(args.features).glob("*.npz"))
    if not paths:
        print(f"no features in {args.features}; run scripts/features.py first")
        return 1

    for path in paths:
        features = SegmentFeatures.load(path)
        if args.skip_channel and features.channel == args.skip_channel:
            print(f"{features.segment}  [{features.channel}]  skipped (held out)")
            continue

        prior = replace(POD_PRIOR, step_s=features.step_s)
        spans = _spans(decode(compression_score(features, expected_ad_fraction=args.prior), prior))
        target = Path(args.out) / f"{features.segment}.proposed.txt"
        target.write_text(
            "".join(
                f"{a * features.step_s:.6f}\t{b * features.step_s:.6f}\tad\n" for a, b in spans
            )
        )
        total = sum(b - a for a, b in spans) * features.step_s
        print(
            f"{features.segment}  [{features.channel}]  {len(spans):2d} candidate break(s), "
            f"{total / 60:5.1f} min ({total / (features.n_steps * features.step_s) * 100:4.1f}% of the hour)"
            f"  -> {target.name}"
        )
    return 0


def _spans(binary: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], binary.astype(np.int8), [0]])
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


if __name__ == "__main__":
    raise SystemExit(main())
