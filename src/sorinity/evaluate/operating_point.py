"""Choosing the mute operating point and scoring it: shared by every training stage.

``scripts/train.py`` (forest alone) and ``scripts/ensemble.py`` (forest + GRU)
both tune the stacker's bias here and print the same tables, so the two stages
are scored identically and their numbers can be compared line for line.
"""

from __future__ import annotations

import numpy as np

from ..models.fuse import DurationPrior, Hysteresis, apply_bias, decide, decode_causal
from .metrics import event_metrics, frame_metrics, product_metrics

#: Product budget the threshold is tuned to: how much real programme audio we
#: are willing to mute per hour. Muting the show is the unforgivable error.
FALSE_MUTE_BUDGET_S_PER_HOUR = 10.0



def apply_decoder(p: np.ndarray, mask: np.ndarray, prior: DurationPrior) -> np.ndarray:
    # The causal decoder, never the offline Viterbi traceback: the operating
    # point is tuned and every latency is reported for the decoder the live
    # detector actually runs. Viterbi would read each break's future.
    return decode_causal(p, prior, mask=mask)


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
