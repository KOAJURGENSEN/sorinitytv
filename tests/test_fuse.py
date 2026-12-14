"""Stacking, duration-constrained decoding, hysteresis, and the gate override."""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.evaluate.metrics import average_precision
from sorinity.models.fuse import (
    DurationPrior,
    Hysteresis,
    Stacker,
    decide,
    decode,
    fit_stacker,
    logit,
    sigmoid,
)

STEP_S = 0.5


def _spans(binary):
    padded = np.concatenate([[0], np.asarray(binary, dtype=np.int8), [0]])
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _truth(n=2000, pods=((400, 700), (1200, 1500))):
    y = np.zeros(n, dtype=np.int8)
    for a, b in pods:
        y[a:b] = 1
    return y


def test_logit_sigmoid_roundtrip_and_saturation():
    p = np.array([1e-12, 0.1, 0.5, 0.9, 1.0 - 1e-12])
    assert np.isfinite(logit(p)).all(), "a saturated branch must stay finite"
    mid = np.array([0.1, 0.5, 0.9])
    assert np.allclose(sigmoid(logit(mid)), mid, atol=1e-9)


def test_stacker_prefers_the_better_branch():
    rng = np.random.default_rng(0)
    n = 8000
    y = (rng.random(n) < 0.3).astype(int)
    weak = np.clip(0.3 + 0.35 * y + rng.normal(0, 0.25, n), 0.01, 0.99)
    strong = np.clip(0.3 + 0.55 * y + rng.normal(0, 0.10, n), 0.01, 0.99)

    stacker = fit_stacker({"weak": weak, "strong": strong}, y)
    assert stacker.w[stacker.branches.index("strong")] > stacker.w[
        stacker.branches.index("weak")
    ]
    stacked = stacker.predict_proba({"weak": weak, "strong": strong})
    assert average_precision(y, stacked) >= average_precision(y, strong) - 1e-3


def test_stacker_works_with_a_single_branch():
    """The missing-branch contract: if the TCN never lands, nothing else changes."""
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, y.size), 0.01, 0.99)
    stacker = fit_stacker({"rf": p}, y)
    assert stacker.branches == ("rf",)
    assert stacker.predict_proba({"rf": p}).shape == y.shape


def test_stacker_rejects_a_missing_branch_at_predict_time():
    stacker = Stacker(branches=("rf", "tcn"), w=np.array([1.0, 1.0]), b=0.0)
    with pytest.raises(KeyError, match="tcn"):
        stacker.predict_proba({"rf": np.array([0.5, 0.5])})


def test_stacker_honours_the_mask():
    rng = np.random.default_rng(2)
    y = (rng.random(2000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, y.size), 0.01, 0.99)
    mask = np.ones(y.size, dtype=bool)
    mask[:500] = False
    corrupted = p.copy()
    corrupted[:500] = 1.0 - corrupted[:500]  # garbage where it is masked
    clean = fit_stacker({"rf": p}, y, mask=mask)
    masked = fit_stacker({"rf": corrupted}, y, mask=mask)
    assert np.allclose(clean.w, masked.w, atol=1e-6), "masked rows influenced the fit"


def test_decode_enforces_the_minimum_ad_duration():
    rng = np.random.default_rng(3)
    y = _truth()
    p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.3, y.size), 1e-3, 1 - 1e-3)
    prior = DurationPrior(step_s=STEP_S, ad_min_s=15.0)
    decoded = decode(p, prior)
    spans = _spans(decoded)
    assert spans, "should find the breaks at all"
    shortest = min(b - a for a, b in spans) * STEP_S
    assert shortest >= prior.ad_min_s - 1e-9


def test_decode_beats_thresholding_on_span_count():
    """The whole point: raw probabilities flicker, the decoder does not."""
    rng = np.random.default_rng(4)
    y = _truth()
    p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.3, y.size), 1e-3, 1 - 1e-3)
    assert len(_spans(p >= 0.5)) > 50, "the test signal should be genuinely noisy"
    assert len(_spans(decode(p, DurationPrior(step_s=STEP_S)))) == len(_spans(y))


def test_decode_bridges_a_masked_region():
    """Masked steps emit neutrally, so the decoder interpolates rather than
    trusting a probability derived from fabricated silence."""
    y = _truth(n=2000, pods=((400, 1000),))
    p = np.where(y == 1, 0.9, 0.1)
    p[600:700] = 0.02           # as if a dropout sat mid-break
    mask = np.ones(p.size, dtype=bool)
    mask[600:700] = False
    bridged = decode(p, DurationPrior(step_s=STEP_S), mask=mask)
    assert bridged[600:700].all(), "a masked dropout should not split a break"


def test_hysteresis_suppresses_a_single_step_spike():
    p = np.full(600, 0.05)
    p[300] = 0.99
    assert decide(p, Hysteresis()).sum() == 0


def test_hysteresis_honours_the_minimum_on_time():
    hyst = Hysteresis(on=0.6, off=0.4, min_on_steps=30, min_off_steps=0, confirm_on_steps=4)
    p = np.concatenate([np.full(50, 0.9), np.full(550, 0.05)])
    out = decide(p, hyst)
    # Muting begins only after the confirmation window, not on the first step.
    assert out[: hyst.confirm_on_steps - 1].sum() == 0
    assert out[hyst.confirm_on_steps : 50].all()
    held = _spans(out)[0]
    assert held[1] - held[0] >= hyst.min_on_steps


def test_hysteresis_confirmation_window_rejects_a_short_burst():
    """A burst shorter than the confirmation window must not engage the mute.

    Without this, dwell time turns a brief spike into `min_on_steps` of muted
    programme -- it amplifies the error instead of suppressing it.
    """
    hyst = Hysteresis(confirm_on_steps=4, min_off_steps=0)
    p = np.full(400, 0.05)
    p[200:203] = 0.99          # three steps, one short of confirmation
    assert decide(p, hyst).sum() == 0
    p[200:205] = 0.99          # now long enough
    assert decide(p, hyst).sum() > 0


def test_gate_forces_a_mute_over_a_low_probability():
    """A fingerprint hit is near-certain and must override, not be averaged."""
    p = np.full(400, 0.05)
    gate = np.zeros(400, dtype=bool)
    gate[100:160] = True
    out = decide(p, Hysteresis(), gate=gate)
    assert out[100:160].all(), "the gate must mute immediately"
    assert out[:100].sum() == 0, "and not before the match"


def test_empty_input_is_handled():
    assert decode(np.zeros(0)).shape == (0,)
    assert decide(np.zeros(0)).shape == (0,)
