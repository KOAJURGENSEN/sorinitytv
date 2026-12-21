"""Scoring, at three altitudes.

Frame-level says whether the classifier works. Event-level says whether the
*boundaries* are right. Product-level says whether anyone would want the
device in their living room -- and those three can disagree sharply. A detector
with 0.92 frame F1 that fragments every break into four mutes is a bad product.

Every metric takes a ``mask`` and honours it. Masked steps are padded silence,
unreviewed audio, channel-change slop, or truncated model context; scoring on
any of them inflates the number.

Conventions:

* Costs are asymmetric. Muting real content is much worse than missing an ad,
  so the headline product number is **false-mute seconds per content hour**,
  not accuracy.
* Onset and offset errors are reported separately throughout. A late onset
  means the viewer hears an advert; a late offset means the device mutes the
  show. They are not interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Boundary tolerances for event matching, in seconds. 2 s is the headline.
DEFAULT_TOLERANCES_S = (1.0, 2.0, 5.0)


def _spans(binary: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` index spans where ``binary`` is truthy."""
    if binary.size == 0:
        return []
    padded = np.concatenate([[0], binary.astype(np.int8), [0]])
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _transitions(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(onsets, offsets)`` as indices of the first step of the new state."""
    if binary.size == 0:
        return np.empty(0, int), np.empty(0, int)
    diff = np.diff(binary.astype(np.int8))
    return np.flatnonzero(diff == 1) + 1, np.flatnonzero(diff == -1) + 1


def _match(truth: np.ndarray, predicted: np.ndarray, tolerance: int) -> list[tuple[int, int]]:
    """Greedy one-to-one matching, closest pairs first.

    Greedy-by-distance rather than Hungarian: with boundaries this sparse the
    two agree, and this stays obvious enough to trust.
    """
    if truth.size == 0 or predicted.size == 0:
        return []
    cost = np.abs(truth[:, None] - predicted[None, :])
    pairs: list[tuple[int, int]] = []
    used_t: set[int] = set()
    used_p: set[int] = set()
    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for i, j in order:
        if cost[i, j] > tolerance:
            break
        if i in used_t or j in used_p:
            continue
        used_t.add(int(i))
        used_p.add(int(j))
        pairs.append((int(truth[i]), int(predicted[j])))
    return pairs


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Area under precision-recall, the step-wise (non-interpolated) estimate.

    Hand-rolled so metrics never depend on sklearn being installed -- the
    Jetson does not have it and should not need it.
    """
    if y.size == 0 or y.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    hits = y[order].astype(np.float64)
    true_positive = np.cumsum(hits)
    precision = true_positive / np.arange(1, hits.size + 1)
    return float((precision * hits).sum() / y.sum())


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney U, with ties getting average rank."""
    positives, negatives = int(y.sum()), int((1 - y).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(score.size, dtype=np.float64)
    ranks[order] = np.arange(1, score.size + 1)
    # Average ranks within tied score groups.
    sorted_score = score[order]
    start = 0
    for end in range(1, sorted_score.size + 1):
        if end == sorted_score.size or sorted_score[end] != sorted_score[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


@dataclass
class FrameMetrics:
    n: int
    prior: float
    threshold: float
    precision: float
    recall: float
    f1: float
    balanced_accuracy: float
    pr_auc: float
    roc_auc: float
    brier: float
    reliability: list[tuple[float, float, int]] = field(default_factory=list)


def frame_metrics(
    y: np.ndarray,
    p: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    threshold: float = 0.5,
    bins: int = 10,
) -> FrameMetrics:
    """Per-step scores. ``prior`` is printed first on purpose: precision,
    recall and F1 are uninterpretable without knowing the positive rate."""
    keep = np.ones(y.shape[0], dtype=bool) if mask is None else mask.astype(bool)
    keep &= np.isfinite(p)
    y, p = y[keep].astype(np.int8), p[keep].astype(np.float64)
    if y.size == 0:
        nan = float("nan")
        return FrameMetrics(0, nan, threshold, nan, nan, nan, nan, nan, nan, nan, [])

    predicted = (p >= threshold).astype(np.int8)
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int(((1 - predicted) & (y == 1)).sum())
    tn = int(((1 - predicted) & (y == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0
        else 0.0
    )
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")

    reliability: list[tuple[float, float, int]] = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if inside.any():
            reliability.append((float(p[inside].mean()), float(y[inside].mean()), int(inside.sum())))

    return FrameMetrics(
        n=int(y.size),
        prior=float(y.mean()),
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=float(f1),
        balanced_accuracy=float(np.nanmean([sensitivity, specificity])),
        pr_auc=average_precision(y, p),
        roc_auc=roc_auc(y, p),
        brier=float(np.mean((p - y) ** 2)),
        reliability=reliability,
    )


@dataclass
class EventMetrics:
    tolerance_s: float
    n_true: int
    n_predicted: int
    precision: float
    recall: float
    f1: float
    #: Signed, in seconds: positive means the prediction was *late*.
    onset_median_error_s: float
    offset_median_error_s: float
    onset_median_abs_s: float
    offset_median_abs_s: float
    pod_detection_rate: float
    mutes_per_pod: float


def event_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    *,
    step_s: float,
    mask: np.ndarray | None = None,
    tolerance_s: float = 2.0,
    pod_coverage: float = 0.5,
) -> EventMetrics:
    """Boundary accuracy, plus whether whole breaks are caught in one piece.

    ``mutes_per_pod`` is the one that catches a detector with good frame
    metrics and bad behaviour: a break muted in four pieces unmutes three
    times mid-advert, which a viewer reads as a malfunction.
    """
    keep = np.ones(y.shape[0], dtype=bool) if mask is None else mask.astype(bool)
    tolerance = int(round(tolerance_s / step_s))

    true_on, true_off = _transitions(y)
    pred_on, pred_off = _transitions(yhat)
    # A boundary inside a masked region is not scoreable either way.
    true_on, true_off = true_on[keep[true_on]], true_off[keep[true_off]]
    pred_on, pred_off = pred_on[keep[pred_on]], pred_off[keep[pred_off]]

    on_pairs = _match(true_on, pred_on, tolerance)
    off_pairs = _match(true_off, pred_off, tolerance)

    matched = len(on_pairs) + len(off_pairs)
    n_true = true_on.size + true_off.size
    n_pred = pred_on.size + pred_off.size
    precision = matched / n_pred if n_pred else float("nan")
    recall = matched / n_true if n_true else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0
        else 0.0
    )

    def errors(pairs: list[tuple[int, int]]) -> tuple[float, float]:
        if not pairs:
            return float("nan"), float("nan")
        delta = np.array([p - t for t, p in pairs], dtype=np.float64) * step_s
        return float(np.median(delta)), float(np.median(np.abs(delta)))

    on_median, on_abs = errors(on_pairs)
    off_median, off_abs = errors(off_pairs)

    pods = [(a, b) for a, b in _spans(y) if keep[a:b].any()]
    detected = 0
    fragments: list[int] = []
    for start, end in pods:
        window = yhat[start:end][keep[start:end]]
        if window.size and window.mean() >= pod_coverage:
            detected += 1
        fragments.append(len(_spans(yhat[start:end])))

    return EventMetrics(
        tolerance_s=tolerance_s,
        n_true=int(n_true),
        n_predicted=int(n_pred),
        precision=precision,
        recall=recall,
        f1=float(f1),
        onset_median_error_s=on_median,
        offset_median_error_s=off_median,
        onset_median_abs_s=on_abs,
        offset_median_abs_s=off_abs,
        pod_detection_rate=detected / len(pods) if pods else float("nan"),
        mutes_per_pod=float(np.mean(fragments)) if fragments else float("nan"),
    )


@dataclass
class ProductMetrics:
    content_hours: float
    ad_hours: float
    #: The headline cost. Muting the show is the failure users will not forgive.
    false_mute_s_per_content_hour: float
    false_mute_events_per_content_hour: float
    longest_false_mute_s: float
    unmuted_ad_s_per_pod_mean: float
    unmuted_ad_s_per_pod_p90: float
    leading_unmuted_s_mean: float      # == mute latency on detected pods
    trailing_unmuted_s_mean: float
    interior_unmuted_s_mean: float
    mute_latency_median_s: float
    mute_latency_p90_s: float
    unmute_latency_median_s: float
    unmute_latency_p90_s: float
    n_pods: int
    n_pods_detected: int


def product_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    *,
    step_s: float,
    mask: np.ndarray | None = None,
) -> ProductMetrics:
    """What the device actually does to the viewer.

    ``leading`` unmuted seconds inside a pod *is* the mute latency, so the two
    are reported together; ``interior`` is the chatter that makes a break feel
    broken even when latency looks fine.
    """
    keep = np.ones(y.shape[0], dtype=bool) if mask is None else mask.astype(bool)
    content = (y == 0) & keep
    content_hours = content.sum() * step_s / 3600.0
    ad_hours = ((y == 1) & keep).sum() * step_s / 3600.0

    false_mute = (yhat == 1) & (y == 0) & keep
    false_spans = _spans(false_mute)
    per_hour = (lambda v: v / content_hours) if content_hours > 0 else (lambda v: float("nan"))

    leading: list[float] = []
    trailing: list[float] = []
    interior: list[float] = []
    totals: list[float] = []
    unmute_lag: list[float] = []
    detected = 0

    pods = [(a, b) for a, b in _spans(y) if keep[a:b].any()]
    for start, end in pods:
        window = yhat[start:end]
        muted = np.flatnonzero(window == 1)
        total_unmuted = float((window == 0).sum() * step_s)
        totals.append(total_unmuted)
        if muted.size == 0:
            leading.append(float((end - start) * step_s))
            trailing.append(0.0)
            interior.append(0.0)
            continue
        detected += 1
        lead = float(muted[0] * step_s)
        trail = float((window.size - 1 - muted[-1]) * step_s)
        leading.append(lead)
        trailing.append(trail)
        interior.append(max(total_unmuted - lead - trail, 0.0))

        # How long the mute persists past the end of the break.
        after = yhat[end:]
        released = np.flatnonzero(after == 0)
        unmute_lag.append(float(released[0] * step_s) if released.size else float("nan"))

    def median(values: list[float]) -> float:
        clean = [v for v in values if np.isfinite(v)]
        return float(np.median(clean)) if clean else float("nan")

    def pct90(values: list[float]) -> float:
        clean = [v for v in values if np.isfinite(v)]
        return float(np.percentile(clean, 90)) if clean else float("nan")

    detected_leads = [lead for lead, (a, b) in zip(leading, pods) if (yhat[a:b] == 1).any()]

    return ProductMetrics(
        content_hours=float(content_hours),
        ad_hours=float(ad_hours),
        false_mute_s_per_content_hour=per_hour(float(false_mute.sum() * step_s)),
        false_mute_events_per_content_hour=per_hour(float(len(false_spans))),
        longest_false_mute_s=float(max((b - a for a, b in false_spans), default=0) * step_s),
        unmuted_ad_s_per_pod_mean=float(np.mean(totals)) if totals else float("nan"),
        unmuted_ad_s_per_pod_p90=pct90(totals),
        leading_unmuted_s_mean=float(np.mean(leading)) if leading else float("nan"),
        trailing_unmuted_s_mean=float(np.mean(trailing)) if trailing else float("nan"),
        interior_unmuted_s_mean=float(np.mean(interior)) if interior else float("nan"),
        mute_latency_median_s=median(detected_leads),
        mute_latency_p90_s=pct90(detected_leads),
        unmute_latency_median_s=median(unmute_lag),
        unmute_latency_p90_s=pct90(unmute_lag),
        n_pods=len(pods),
        n_pods_detected=detected,
    )
