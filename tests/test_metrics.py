"""Metrics with hand-computed answers.

Without these you report a wrong number, which is worse than reporting none.
"""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.evaluate.metrics import (
    average_precision,
    event_metrics,
    frame_metrics,
    product_metrics,
    roc_auc,
)

STEP_S = 0.5


def test_average_precision_on_a_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    assert average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_average_precision_on_the_worst_ranking():
    y = np.array([0, 0, 1, 1])
    # Ranked worst-first, the two positives land at k=3 and k=4, giving
    # precisions of 1/3 and 2/4; average precision is their mean.
    assert average_precision(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(
        (1 / 3 + 2 / 4) / 2
    )


def test_roc_auc_handles_ties():
    y = np.array([0, 1])
    assert roc_auc(y, np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_frame_metrics_reports_the_prior():
    y = np.zeros(100, dtype=np.int8)
    y[:25] = 1
    fm = frame_metrics(y, y.astype(float))
    assert fm.prior == pytest.approx(0.25)
    assert fm.precision == pytest.approx(1.0)
    assert fm.recall == pytest.approx(1.0)


def test_frame_metrics_honours_the_mask():
    y = np.zeros(100, dtype=np.int8)
    y[:50] = 1
    p = y.astype(float).copy()
    p[:25] = 0.0                      # wrong, but masked away
    mask = np.ones(100, dtype=bool)
    mask[:25] = False
    assert frame_metrics(y, p, mask=mask).recall == pytest.approx(1.0)
    assert frame_metrics(y, p).recall == pytest.approx(0.5)


def test_event_matching_respects_the_tolerance():
    y = np.zeros(400, dtype=np.int8)
    y[100:200] = 1
    yhat = np.zeros(400, dtype=np.int8)
    yhat[108:200] = 1                 # onset 4 s late, offset exact
    assert event_metrics(y, yhat, step_s=STEP_S, tolerance_s=2.0).recall == pytest.approx(0.5)
    assert event_metrics(y, yhat, step_s=STEP_S, tolerance_s=5.0).recall == pytest.approx(1.0)


def test_event_metrics_separate_onset_from_offset():
    """A late onset costs the viewer an advert; a late offset mutes the show."""
    y = np.zeros(400, dtype=np.int8)
    y[100:200] = 1
    yhat = np.zeros(400, dtype=np.int8)
    yhat[104:196] = 1                 # +2 s on, -2 s off
    em = event_metrics(y, yhat, step_s=STEP_S, tolerance_s=5.0)
    assert em.onset_median_error_s == pytest.approx(+2.0)
    assert em.offset_median_error_s == pytest.approx(-2.0)


def test_fragmentation_is_counted():
    y = np.zeros(400, dtype=np.int8)
    y[100:200] = 1
    yhat = np.zeros(400, dtype=np.int8)
    yhat[100:120] = 1
    yhat[140:160] = 1
    yhat[180:200] = 1                 # one break muted in three pieces
    assert event_metrics(y, yhat, step_s=STEP_S).mutes_per_pod == pytest.approx(3.0)


def test_false_mute_is_per_content_hour():
    # 7200 steps = 1 h. 1200 steps of ad, so 3000 s of content.
    y = np.zeros(7200, dtype=np.int8)
    y[:1200] = 1
    yhat = np.zeros(7200, dtype=np.int8)
    yhat[2000:2120] = 1               # 120 steps = 60 s of false mute
    pm = product_metrics(y, yhat, step_s=STEP_S)
    assert pm.content_hours == pytest.approx(3000 / 3600)
    assert pm.false_mute_s_per_content_hour == pytest.approx(60.0 / (3000 / 3600))
    assert pm.longest_false_mute_s == pytest.approx(60.0)
    assert pm.false_mute_events_per_content_hour == pytest.approx(1 / (3000 / 3600))


def test_latency_splits_leading_trailing_interior():
    y = np.zeros(400, dtype=np.int8)
    y[100:200] = 1                    # a 50 s break
    yhat = np.zeros(400, dtype=np.int8)
    yhat[110:150] = 1
    yhat[160:195] = 1                 # 5 s gap mid-break, 2.5 s short at the end
    pm = product_metrics(y, yhat, step_s=STEP_S)
    assert pm.leading_unmuted_s_mean == pytest.approx(5.0)    # 10 steps
    assert pm.trailing_unmuted_s_mean == pytest.approx(2.5)   # 5 steps
    assert pm.interior_unmuted_s_mean == pytest.approx(5.0)   # the gap
    assert pm.mute_latency_median_s == pytest.approx(5.0)


def test_undetected_pod_counts_as_fully_unmuted():
    y = np.zeros(400, dtype=np.int8)
    y[100:200] = 1
    pm = product_metrics(y, np.zeros(400, dtype=np.int8), step_s=STEP_S)
    assert pm.n_pods == 1 and pm.n_pods_detected == 0
    assert pm.leading_unmuted_s_mean == pytest.approx(50.0)
