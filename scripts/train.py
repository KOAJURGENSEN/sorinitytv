#!/usr/bin/env python3
"""Train the detector and score it on a fully held-out channel.

    scripts/train.py --holdout "Discovery Channel"
    scripts/train.py work/features labels/labels.jsonl --holdout "Discovery Channel"

What this script is careful about, in order of how badly each would inflate the
result:

* **The held-out channel never appears in training.** Not in the forest, not in
  the bag-of-words codebook, not in the stacker, not in the threshold choice.
* **The stacker sees only out-of-fold predictions.** Folds are grouped by
  channel, and the codebook is refitted inside every fold -- fitting it once
  over all channels would leak timbre across the split.
* **The operating threshold is chosen on out-of-fold data** to meet a
  false-mute budget, then frozen before the holdout is scored even once.
* **Masked steps are dropped everywhere**: padded silence, unreviewed audio,
  and the continuity guards the recorder itself reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.dataset.labels import read_labels, targets  # noqa: E402
from sorinity.evaluate.metrics import (  # noqa: E402
    event_metrics,
    frame_metrics,
    product_metrics,
)
from sorinity.evaluate.splits import group_kfold  # noqa: E402
from sorinity.features import mfcc as mfcc_mod  # noqa: E402
from sorinity.features.extract import SegmentFeatures  # noqa: E402
from sorinity.models.forest import export_forest, fit_forest, importances, rf_matrix  # noqa: E402
from sorinity.models.fuse import DurationPrior, Hysteresis, decide, decode, fit_stacker  # noqa: E402

#: Product budget the threshold is tuned to: how much real programme audio we
#: are willing to mute per hour. Muting the show is the unforgivable error.
FALSE_MUTE_BUDGET_S_PER_HOUR = 10.0


@dataclass
class Example:
    """One segment, aligned: features, targets, and what is scoreable."""

    features: SegmentFeatures
    y: np.ndarray
    mask: np.ndarray          # labelled AND usable
    channel: str

    @property
    def n(self) -> int:
        return self.y.shape[0]


def load_examples(feature_dir: Path, label_path: Path) -> list[Example]:
    labels = read_labels(label_path)
    out: list[Example] = []
    for path in sorted(Path(feature_dir).glob("*.npz")):
        features = SegmentFeatures.load(path)
        label_file = labels.get(features.segment)
        if label_file is None:
            print(f"  - {features.segment}: no labels, skipped")
            continue
        if not features.channel:
            print(f"  - {features.segment}: no channel, skipped (grouped split needs one)")
            continue
        y, labeled = targets(label_file, n_steps=features.n_steps, step_s=features.step_s)
        mask = labeled & features.usable
        out.append(Example(features, y, mask, features.channel))
        print(
            f"  + {features.segment}  [{features.channel}]  "
            f"{int(mask.sum())}/{features.n_steps} scoreable, "
            f"ad prior {y[mask].mean() if mask.any() else float('nan'):.3f}"
        )
    return out


def measure_prior(examples: list["Example"], *, step_s: float) -> DurationPrior:
    """Fit the duration prior to the labels, on training channels only.

    The defaults are guesses, and one of them was badly wrong: a 30 s minimum
    for programme audio let the decoder carve "content" gaps inside a single
    break, fragmenting it into several mutes. Measured here, the shortest real
    stretch between two breaks is over two minutes.

    Fitted on the training pool alone -- measuring it over the holdout too
    would leak that channel's break structure into the decoder, which is a
    quieter version of the same mistake as training on it.
    """
    pods: list[float] = []
    gaps: list[float] = []
    for example in examples:
        spans = _label_spans(example.y)
        pods += [(b - a) * step_s for a, b in spans]
        gaps += [(b[0] - a[1]) * step_s for a, b in zip(spans, spans[1:])]

    if not pods or not gaps:
        return DurationPrior(step_s=step_s)

    # p10 rather than the minimum: one mislabelled 10 s fragment should not
    # set the floor for every decode.
    return DurationPrior(
        step_s=step_s,
        ad_min_s=max(float(np.percentile(pods, 10)), 2 * step_s),
        ad_mean_s=float(np.mean(pods)),
        content_min_s=max(float(np.percentile(gaps, 10)), 2 * step_s),
        content_mean_s=float(np.mean(gaps)),
    )


def _label_spans(y: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], np.asarray(y, dtype=np.int8), [0]])
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def forest_branch(
    train: list[Example], test: list[Example], *, codebook_size: int, seed: int
) -> tuple[np.ndarray, object, list[str]]:
    """Fit the codebook and forest on ``train`` only; predict ``test``.

    The codebook is fitted *here*, inside the fold, on training segments alone.
    Hoisting it out would be transductive leakage and is the single least
    visible way to get a good number that means nothing.
    """
    codebook = None
    if codebook_size > 0:
        pool = np.concatenate([e.features.mfcc_sub for e in train], axis=0)
        codebook = mfcc_mod.fit_codebook(pool, k=codebook_size, seed=seed)

    x_train, names = _matrix(train, codebook)
    y_train = np.concatenate([e.y[e.mask] for e in train])
    model = fit_forest(x_train, y_train, feature_names=names, seed=seed)

    predictions = []
    for example in test:
        x, _ = rf_matrix(example.features, codebook)
        predictions.append(model.predict_proba(x)[:, 1])
    return np.concatenate(predictions) if predictions else np.zeros(0), model, names


def _matrix(examples: list[Example], codebook) -> tuple[np.ndarray, list[str]]:
    blocks, names = [], []
    for example in examples:
        x, names = rf_matrix(example.features, codebook)
        blocks.append(x[example.mask])
    return np.concatenate(blocks, axis=0), names


def apply_bias(p: np.ndarray, bias: float) -> np.ndarray:
    """Shift the operating point in log-odds space.

    Thresholding the probability *before* the decoder is not monotone in the
    decoded output -- the HMM reasons about the probabilities themselves, so
    clipping them changes the evidence rather than the operating point. A logit
    shift moves the decision boundary while leaving the evidence intact.
    """
    from sorinity.models.fuse import logit, sigmoid

    return sigmoid(logit(p) - bias)


def sweep_operating_points(
    y: np.ndarray,
    p: np.ndarray,
    mask: np.ndarray,
    *,
    step_s: float,
    prior: DurationPrior,
    hysteresis: Hysteresis,
) -> list[tuple[float, float, float]]:
    """``[(bias, false_mute_s_per_h, ad_recall)]`` across the whole range."""
    curve = []
    for bias in np.arange(-2.0, 4.01, 0.25):
        decoded = decide(apply_decoder(apply_bias(p, float(bias)), mask, prior), hysteresis)
        cost = product_metrics(
            y, decoded, step_s=step_s, mask=mask
        ).false_mute_s_per_content_hour
        scoreable = mask & (y == 1)
        recall = float(decoded[scoreable].mean()) if scoreable.any() else 0.0
        curve.append((float(bias), float(cost), recall))
    return curve


def choose_operating_point(
    y: np.ndarray,
    p: np.ndarray,
    mask: np.ndarray,
    *,
    step_s: float,
    prior: DurationPrior,
    hysteresis: Hysteresis,
    budget_s: float = FALSE_MUTE_BUDGET_S_PER_HOUR,
) -> tuple[float, float, float, list[tuple[float, float, float]]]:
    """Maximize ad recall **subject to** the false-mute budget.

    Not "the first bias that meets the budget": cost is not monotone in bias.
    The minimum-duration decoder commits to mutes of at least ``ad_min_s``, so
    false-mute time is quantized into 15-second lumps and collapses abruptly --
    a naive walk stops at a degenerate point that satisfies the budget by never
    muting at all, which scores a perfect cost and a useless product.

    If nothing meets the budget, the cheapest point is returned, and the caller
    reports that the budget was unreachable rather than pretending otherwise.
    """
    curve = sweep_operating_points(
        y, p, mask, step_s=step_s, prior=prior, hysteresis=hysteresis
    )
    affordable = [row for row in curve if np.isfinite(row[1]) and row[1] <= budget_s]
    if affordable:
        bias, cost, recall = max(affordable, key=lambda row: row[2])
    else:
        bias, cost, recall = min(
            (row for row in curve if np.isfinite(row[1])),
            key=lambda row: row[1],
            default=(0.0, float("inf"), 0.0),
        )
    return bias, cost, recall, curve


def apply_decoder(p: np.ndarray, mask: np.ndarray, prior: DurationPrior) -> np.ndarray:
    return decode(p, prior, mask=mask)


def report(title: str, y, p, decoded, mask, *, step_s: float, threshold: float) -> dict:
    """Print the three-altitude table and return it for the bundle."""
    fm = frame_metrics(y, p, mask=mask, threshold=threshold)
    e2 = event_metrics(y, decoded, step_s=step_s, mask=mask, tolerance_s=2.0)
    e5 = event_metrics(y, decoded, step_s=step_s, mask=mask, tolerance_s=5.0)
    pm = product_metrics(y, decoded, step_s=step_s, mask=mask)

    print(f"\n  {title}")
    print(f"    frame   n={fm.n}  ad prior={fm.prior:.3f}")
    print(f"            P={fm.precision:.3f} R={fm.recall:.3f} F1={fm.f1:.3f}  "
          f"PR-AUC={fm.pr_auc:.3f} ROC-AUC={fm.roc_auc:.3f}  Brier={fm.brier:.4f}")
    print(f"    event   tau=2s  P={e2.precision:.2f} R={e2.recall:.2f} F1={e2.f1:.2f}   "
          f"tau=5s  F1={e5.f1:.2f}")
    print(f"            onset {e2.onset_median_error_s:+.1f}s  offset {e2.offset_median_error_s:+.1f}s  "
          f"pods detected {e5.pod_detection_rate:.2f}  mutes/pod {e5.mutes_per_pod:.1f}")
    print(f"    product false mute {pm.false_mute_s_per_content_hour:.1f} s/content-h "
          f"({pm.false_mute_events_per_content_hour:.1f} events/h, longest {pm.longest_false_mute_s:.0f}s)")
    print(f"            unmuted ad {pm.unmuted_ad_s_per_pod_mean:.1f}s/pod "
          f"(lead {pm.leading_unmuted_s_mean:.1f} trail {pm.trailing_unmuted_s_mean:.1f} "
          f"interior {pm.interior_unmuted_s_mean:.1f})")
    print(f"            mute latency median {pm.mute_latency_median_s:.1f}s p90 {pm.mute_latency_p90_s:.1f}s  "
          f"| pods {pm.n_pods_detected}/{pm.n_pods}")
    return {"frame": fm.__dict__, "event_2s": e2.__dict__, "event_5s": e5.__dict__,
            "product": pm.__dict__}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("features", nargs="?", default="work/features", type=Path)
    parser.add_argument("labels", nargs="?", default="labels/labels.jsonl", type=Path)
    parser.add_argument("--holdout", required=True, help="channel to hold out entirely")
    parser.add_argument("--codebook", type=int, default=mfcc_mod.DEFAULT_CODEBOOK_SIZE,
                        help="bag-of-words size; 0 disables the BoAW block")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="CHANNEL",
        help="drop a channel entirely; use for degenerate ones (e.g. an "
             "ad-free movie hour, which teaches 'movie audio = content')",
    )
    parser.add_argument("--budget", type=float, default=FALSE_MUTE_BUDGET_S_PER_HOUR,
                        help="false-mute seconds per content hour to respect")
    parser.add_argument("--out", default="work/models", type=Path)
    args = parser.parse_args()

    if not args.labels.exists():
        print(f"no labels at {args.labels} -- label in Audacity and ingest them first")
        return 2

    print(f"loading {args.features} + {args.labels}")
    examples = load_examples(args.features, args.labels)
    if args.exclude:
        before = len(examples)
        examples = [e for e in examples if e.channel not in args.exclude]
        print(f"excluded {args.exclude}: {before - len(examples)} segment(s) dropped")
    if not examples:
        print("nothing usable")
        return 1

    held = [e for e in examples if e.channel == args.holdout]
    train_pool = [e for e in examples if e.channel != args.holdout]
    if not held:
        print(f"! holdout {args.holdout!r} has no labelled data; "
              f"have {sorted({e.channel for e in examples})}")
        return 2
    if len({e.channel for e in train_pool}) < 2:
        print("! need >= 2 training channels to cross-validate the stacker")
        return 2

    step_s = examples[0].features.step_s
    hysteresis = Hysteresis()

    # --- out-of-fold predictions over the training channels ------------------
    # Folds are grouped by channel and the codebook is refitted inside each
    # one; see forest_branch.
    prior = measure_prior(train_pool, step_s=step_s)
    print(f"\nduration prior measured on training channels only:")
    print(f"  ad      min {prior.ad_min_s:6.1f}s  mean {prior.ad_mean_s:6.1f}s")
    print(f"  content min {prior.content_min_s:6.1f}s  mean {prior.content_mean_s:6.1f}s")

    print(f"\nout-of-fold over {sorted({e.channel for e in train_pool})}")
    splits = group_kfold([e.channel for e in train_pool])
    oof = np.full(sum(e.n for e in train_pool), np.nan)
    offsets = np.cumsum([0] + [e.n for e in train_pool])

    for split in splits:
        tr = [train_pool[i] for i in split.train]
        te = [train_pool[i] for i in split.test]
        predicted, _, _ = forest_branch(tr, te, codebook_size=args.codebook, seed=args.seed)
        at = 0
        for i in split.test:
            oof[offsets[i] : offsets[i + 1]] = predicted[at : at + train_pool[i].n]
            at += train_pool[i].n
        print(f"  fold {split.fold}: held {split.held_out}, "
              f"trained on {len(tr)} segment(s)")

    y_oof = np.concatenate([e.y for e in train_pool])
    mask_oof = np.concatenate([e.mask for e in train_pool])

    # --- stacker, then the frozen operating point ---------------------------
    stacker = fit_stacker({"rf": oof}, y_oof, mask=mask_oof)
    p_oof = stacker.predict_proba({"rf": oof})
    bias, oof_cost, oof_recall, curve = choose_operating_point(
        y_oof, p_oof, mask_oof, step_s=step_s, prior=prior, hysteresis=hysteresis,
        budget_s=args.budget,
    )
    print(f"\nstacker  branches={stacker.branches} w={np.round(stacker.w, 3)} b={stacker.b:+.3f}")
    budget_met = oof_cost <= args.budget
    print(f"operating point  bias={bias:+.2f}  "
          f"(OOF false mute {oof_cost:.1f} s/content-h, ad recall {oof_recall:.3f}) -- FROZEN")
    if not budget_met:
        print(f"  ! no operating point met the {args.budget:.0f} s/content-h "
              f"budget; this is the cheapest available. The classifier is too weak to mute "
              f"safely -- do not ship this to a live TV.")
    print("  tradeoff curve (bias, false mute s/content-h, ad recall):")
    for b, c, r in curve[::2]:
        flag = " <-" if abs(b - bias) < 1e-9 else ""
        print(f"    {b:+.2f}  {c:8.1f}  {r:.3f}{flag}")

    decoded_oof = decide(apply_decoder(apply_bias(p_oof, bias), mask_oof, prior), hysteresis)
    oof_table = report("OUT-OF-FOLD (training channels)", y_oof, p_oof, decoded_oof,
                       mask_oof, step_s=step_s, threshold=0.5)

    # --- refit on every training channel, score the holdout once ------------
    predicted, model, names = forest_branch(
        train_pool, held, codebook_size=args.codebook, seed=args.seed
    )
    y_held = np.concatenate([e.y for e in held])
    mask_held = np.concatenate([e.mask for e in held])
    p_held = stacker.predict_proba({"rf": predicted})
    decoded_held = decide(apply_decoder(apply_bias(p_held, bias), mask_held, prior), hysteresis)
    held_table = report(f"HELD-OUT CHANNEL ({args.holdout})", y_held, p_held, decoded_held,
                        mask_held, step_s=step_s, threshold=0.5)

    print("\n  top features")
    for name, weight in importances(model, names, top=12):
        print(f"    {weight:6.3f}  {name}")

    gap = oof_table["frame"]["pr_auc"] - held_table["frame"]["pr_auc"]
    print(f"\n  generalization gap (PR-AUC, OOF - holdout): {gap:+.3f}")

    # --- bundle -------------------------------------------------------------
    args.out.mkdir(parents=True, exist_ok=True)
    bundle_path = args.out / "bundle-rf.npz"
    forest = export_forest(model, names)
    np.savez_compressed(
        bundle_path,
        **forest.to_npz(),
        meta=json.dumps(
            {
                "feature_names": names,
                "stacker": stacker.to_dict(),
                "bias": bias,
                "step_s": step_s,
                "holdout": args.holdout,
                "prior": prior.__dict__,
                "hysteresis": hysteresis.__dict__,
                "codebook_size": args.codebook,
            }
        ),
    )
    print(f"\nwrote {bundle_path} ({bundle_path.stat().st_size / 1024**2:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
