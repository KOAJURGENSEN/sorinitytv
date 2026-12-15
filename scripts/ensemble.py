#!/usr/bin/env python3
"""Stack the trained forest with the mn10 GRU: the logistic regression on top.

    scripts/train.py --holdout none --out work/models          # forest + oof-rf.npz
    scripts/ensemble.py work/models --gru-oof hf/gru/latest/gru_oof.npz
    # -> work/models/ensemble/bundle-ensemble.npz

    .venv/bin/python -m sorinity.live --bundle work/models/ensemble/bundle-ensemble.npz \\
        --gru hf/gru/latest --device "USB PnP"

Reads the forest run's ``bundle-rf.npz`` and ``oof-rf.npz`` and the GRU
notebook's ``gru_oof.npz``. Fits three numbers (a weight per model's logit and
an intercept) on predictions that are out-of-fold for *both* models, re-tunes
the mute bias with the causal decoder to the same false-mute budget, and
writes a copy of the forest bundle carrying the new stacker. See
``sorinity.ensemble``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.ensemble import EnsembleError, ForestOof, fit_ensemble  # noqa: E402
from sorinity.live.bundle import rebundle  # noqa: E402
from sorinity.models.gru_oof import GruOof  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("forest_run", type=Path, help="train.py --out folder (bundle-rf.npz + oof-rf.npz)")
    parser.add_argument("--gru-oof", type=Path, required=True, help="gru_oof.npz from the mn10 notebook")
    parser.add_argument("--out", type=Path, default=None, help="default: FOREST_RUN/ensemble")
    parser.add_argument("--budget", type=float, default=None,
                        help="false-mute s per content hour (default: the forest run's)")
    parser.add_argument("--ad-min-s", type=float, default=None,
                        help="shortest ad break the decoder believes in, seconds (default: the "
                             "forest run's measured p10 of labelled breaks). Needs no retraining: "
                             "the bias is re-tuned with it and the bundle carries it")
    parser.add_argument("--content-min-s", type=float, default=None,
                        help="shortest programme stretch between breaks, seconds (default: the "
                             "forest run's measured p10); same no-retraining contract as --ad-min-s")
    args = parser.parse_args(argv)

    bundle, oof_path = args.forest_run / "bundle-rf.npz", args.forest_run / "oof-rf.npz"
    for p in (bundle, oof_path, args.gru_oof):
        if not p.exists():
            print(f"missing {p}")
            return 2
    forest = ForestOof.load(oof_path)
    gru = GruOof.load(args.gru_oof, step_s=forest.step_s)
    print(f"forest run {args.forest_run} (holdout {forest.holdout}), "
          f"GRU run {gru.run_id} ({gru.meta.get('logo_steps')} steps per leave-one-genre-out model)")
    if forest.holdout:
        print(f"  ! held-out genre {forest.holdout!r}: the GRU's out-of-fold models for the other "
              f"genres did train on it, so the held-out score is slightly optimistic. "
              f"The deploy run (holdout none) has no such leak.")

    prior, overrides = forest.prior, {}
    for flag, field in (("--ad-min-s", "ad_min_s"), ("--content-min-s", "content_min_s")):
        value = getattr(args, field)
        if value is None:
            continue
        if value < 2 * prior.step_s:
            print(f"! {flag} must be at least two steps ({2 * prior.step_s:g} s)")
            return 2
        overrides[field] = float(value)
    prior = dataclasses.replace(prior, **overrides)
    measured = forest.prior.__dict__
    print(f"duration prior: ad min {prior.ad_min_s:.1f}s mean {prior.ad_mean_s:.1f}s, "
          f"content min {prior.content_min_s:.1f}s mean {prior.content_mean_s:.1f}s"
          + "".join(f"  ({k} overridden; forest run measured {measured[k]:.1f}s)" for k in overrides))

    try:
        result = fit_ensemble(forest, gru, budget_s=args.budget, prior=prior)
    except EnsembleError as exc:
        print(f"! {exc}")
        return 2
    for role, rows in (("out-of-fold", result.oof_rows), ("held-out", result.held_rows)):
        if rows.dropped:
            print(f"  - {role}: {len(rows.dropped)} hour(s) without a GRU prediction, skipped: "
                  f"{', '.join(rows.dropped[:5])}{' ...' if len(rows.dropped) > 5 else ''}")

    s = result.stacker
    print(f"\nstacker  {' + '.join(f'{w:.3f}*logit({n})' for n, w in zip(s.branches, s.w))} {s.b:+.3f}")
    print("out-of-fold PR-AUC, same steps:")
    for name, value in result.pr_auc_alone.items():
        print(f"  {name:4s} alone  {value:.3f}")
    print(f"  combined    {result.pr_auc_combined:.3f}")

    fa = forest.meta.get("forest_alone")
    print(f"\noperating point  bias={result.bias:+.2f}  (OOF false mute {result.false_mute_s_per_h:.1f} "
          f"s/content-h, ad recall {result.ad_recall:.3f})")
    if fa:
        print(f"  forest alone was bias={fa['bias']:+.2f}  (false mute {fa['false_mute_s_per_h']:.1f} "
              f"s/content-h, ad recall {fa['ad_recall']:.3f})")
    if not result.budget_met:
        print(f"  ! no operating point met the {result.budget_s:.0f} s/content-h budget; "
              f"do not ship this to a live TV.")
    print("  tradeoff curve (bias, false mute s/content-h, ad recall):")
    for b, c, r in result.curve[::2]:
        print(f"    {b:+.2f}  {c:8.1f}  {r:.3f}{' <-' if abs(b - result.bias) < 1e-9 else ''}")

    out = args.out or args.forest_run / "ensemble"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "bundle-ensemble.npz"
    # The bias was tuned with this prior, so the live decoder must run with it too.
    rebundle(bundle, dst, stacker=s, bias=result.bias, gru_run_id=gru.run_id,
             expect_sha256=forest.meta.get("forest_sha256"),
             extra_meta={"prior": result.prior.__dict__})
    summary = {
        "gru_run_id": gru.run_id, "holdout": forest.holdout, "stacker": s.to_dict(),
        "prior": result.prior.__dict__,
        "bias": result.bias, "budget_s": result.budget_s, "budget_met": result.budget_met,
        "false_mute_s_per_h": result.false_mute_s_per_h, "ad_recall": result.ad_recall,
        "pr_auc_alone": result.pr_auc_alone, "pr_auc_combined": result.pr_auc_combined,
        "forest_alone": fa, "out_of_fold": result.oof_table, "held_out": result.held_table,
    }
    (out / "ensemble_report.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {dst} ({dst.stat().st_size / 1024**2:.1f} MiB) and ensemble_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
