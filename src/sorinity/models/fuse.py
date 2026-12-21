"""Combining branch probabilities, then turning them into a mute decision.

Four stages, each doing one job:

1. :func:`fit_stacker` -- a logistic layer over the branches. It consumes
   **logits**, not probabilities: stacking in logit space is what makes this a
   principled combination rather than an approximate weighted average, and it
   keeps a confident branch from being flattened by the squashing.

2. :func:`decode` -- a two-state HMM with *minimum* durations, by Viterbi. Raw
   per-step probabilities flicker; a break is never 1.5 seconds long. Encoding
   "an advert lasts at least 15 s, a programme segment at least 30 s" removes
   almost all chatter without blurring the boundaries a median filter would.

3. :class:`Hysteresis` -- separate on and off thresholds plus dwell times, so a
   decision near the threshold cannot oscillate.

4. The fingerprint gate, passed to :func:`decide` -- a **high-precision
   override**, not another blended input. A fingerprint match is near-certain
   and arrives much sooner than the classifier can accumulate context, so
   averaging it into a 0.7 probability would throw away both properties.

The stacker deliberately supports a *missing* branch: ``branches`` is a tuple
and the fitter takes a mapping, so without the GRU (no ``--gru``) the stacker
refits over the forest alone and nothing downstream changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

_EPS = 1e-6


def logit(p: np.ndarray, *, eps: float = _EPS) -> np.ndarray:
    """Log-odds, clipped so a saturated branch stays finite."""
    q = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(q / (1.0 - q))


def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


@dataclass
class Stacker:
    branches: tuple[str, ...]
    w: np.ndarray                      # (len(branches),)
    b: float = 0.0

    def predict_proba(self, p: Mapping[str, np.ndarray]) -> np.ndarray:
        missing = [name for name in self.branches if name not in p]
        if missing:
            raise KeyError(f"stacker needs branch(es) {missing}; got {sorted(p)}")
        z = np.full(np.asarray(p[self.branches[0]]).shape[0], self.b, dtype=np.float64)
        for weight, name in zip(self.w, self.branches):
            z += weight * logit(p[name])
        return sigmoid(z)

    def to_dict(self) -> dict:
        return {"branches": list(self.branches), "w": self.w.tolist(), "b": float(self.b)}

    @classmethod
    def from_dict(cls, raw: dict) -> "Stacker":
        return cls(tuple(raw["branches"]), np.asarray(raw["w"], dtype=np.float64), float(raw["b"]))


def fit_stacker(
    oof: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    l2: float = 1.0,
    iters: int = 50,
) -> Stacker:
    """L2-regularized logistic regression on branch logits, by IRLS.

    ``oof`` must hold **out-of-fold** predictions. Fitting this on in-sample
    predictions is the classic stacking mistake: the base models look far more
    confident on their own training data than they ever will at inference, so
    the learned weights are tuned to a distribution that never recurs. It is
    invisible offline and shows up only as a disappointing live test.
    """
    branches = tuple(sorted(oof))
    if not branches:
        raise ValueError("no branches to stack")

    columns = [logit(oof[name]) for name in branches]
    x = np.column_stack(columns + [np.ones(columns[0].shape[0])])
    target = np.asarray(y, dtype=np.float64)

    keep = np.isfinite(x).all(axis=1) & np.isfinite(target)
    if mask is not None:
        keep &= mask.astype(bool)
    x, target = x[keep], target[keep]
    if x.shape[0] == 0:
        raise ValueError("no usable rows to fit the stacker on")

    # Penalize the slopes but not the intercept: the prior is not a free lunch
    # to be shrunk toward zero.
    penalty = np.eye(x.shape[1]) * l2
    penalty[-1, -1] = 0.0

    w = np.zeros(x.shape[1], dtype=np.float64)
    for _ in range(iters):
        mu = sigmoid(x @ w)
        weights = np.clip(mu * (1.0 - mu), 1e-9, None)
        z = x @ w + (target - mu) / weights
        lhs = x.T @ (x * weights[:, None]) + penalty
        try:
            new = np.linalg.solve(lhs, x.T @ (weights * z))
        except np.linalg.LinAlgError:
            break
        if np.allclose(new, w, atol=1e-9):
            w = new
            break
        w = new

    return Stacker(branches=branches, w=w[:-1], b=float(w[-1]))


@dataclass(frozen=True)
class DurationPrior:
    """How long breaks and programme segments actually last.

    Minimum durations are the useful part. Raw per-step probabilities flicker
    around the threshold, and a median filter suppresses that only by blurring
    the boundaries -- the thing we are trying to locate. A hard "an advert
    lasts at least ``ad_min_s``" constraint removes the flicker while leaving
    a real boundary exactly where it was.
    """

    step_s: float = 0.5
    ad_min_s: float = 15.0        # the shortest spot that actually airs
    ad_mean_s: float = 150.0      # a pod is typically 2-3 minutes
    content_min_s: float = 30.0
    content_mean_s: float = 600.0

    def chain_lengths(self) -> tuple[int, int]:
        """``(content_steps, ad_steps)``, each at least 2 states."""
        return (
            max(int(round(self.content_min_s / self.step_s)), 2),
            max(int(round(self.ad_min_s / self.step_s)), 2),
        )


def decode(
    p_ad: np.ndarray,
    prior: DurationPrior | None = None,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Viterbi over a two-state chain with minimum durations. Returns 0/1.

    Each state is expanded into ``min_steps`` copies that must be traversed in
    order, so leaving early is structurally impossible rather than merely
    unlikely. The mean duration enters as the self-transition probability of
    the final copy, ``p_stay = 1 - step_s / mean_s``.

    Masked steps emit neutrally (log 0.5 either way), so the decoder bridges a
    dropout using the evidence either side instead of being driven by a
    probability derived from fabricated silence.
    """
    prior = prior or DurationPrior()
    p = np.clip(np.asarray(p_ad, dtype=np.float64), _EPS, 1.0 - _EPS)
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int8)

    n_content, n_ad = prior.chain_lengths()
    total = n_content + n_ad
    last_content, last_ad = n_content - 1, total - 1

    emit_ad = np.log(p)
    emit_content = np.log1p(-p)
    if mask is not None:
        neutral = ~mask.astype(bool)
        emit_ad[neutral] = np.log(0.5)
        emit_content[neutral] = np.log(0.5)

    stay_content = np.log(max(1.0 - prior.step_s / prior.content_mean_s, _EPS))
    leave_content = np.log(max(prior.step_s / prior.content_mean_s, _EPS))
    stay_ad = np.log(max(1.0 - prior.step_s / prior.ad_mean_s, _EPS))
    leave_ad = np.log(max(prior.step_s / prior.ad_mean_s, _EPS))

    delta = np.full(total, -np.inf)
    # Start at the end of either chain: the recording did not begin at a
    # boundary, so no minimum duration should be imposed at t = 0.
    delta[last_content] = emit_content[0] + np.log(0.5)
    delta[last_ad] = emit_ad[0] + np.log(0.5)

    back = np.zeros((n, total), dtype=np.int16)
    content_sources = np.arange(n_content - 1)
    ad_sources = np.arange(n_content, total - 1)

    for t in range(1, n):
        new = np.empty(total)
        step = back[t]

        # Content chain: enter from the end of the ad chain, else advance.
        new[0] = emit_content[t] + delta[last_ad] + leave_ad
        step[0] = last_ad
        new[1:n_content] = emit_content[t] + delta[content_sources]
        step[1:n_content] = content_sources
        # The final copy may also hold, which is where mean duration acts.
        advance = delta[n_content - 2]
        hold = delta[last_content] + stay_content
        if hold > advance:
            new[last_content] = emit_content[t] + hold
            step[last_content] = last_content
        else:
            new[last_content] = emit_content[t] + advance
            step[last_content] = n_content - 2

        # Ad chain, mirrored.
        new[n_content] = emit_ad[t] + delta[last_content] + leave_content
        step[n_content] = last_content
        new[n_content + 1 :] = emit_ad[t] + delta[ad_sources]
        step[n_content + 1 :] = ad_sources
        advance = delta[total - 2]
        hold = delta[last_ad] + stay_ad
        if hold > advance:
            new[last_ad] = emit_ad[t] + hold
            step[last_ad] = last_ad
        else:
            new[last_ad] = emit_ad[t] + advance
            step[last_ad] = total - 2

        delta = new

    state = int(np.argmax(delta))
    path = np.empty(n, dtype=np.int16)
    path[-1] = state
    for t in range(n - 1, 0, -1):
        state = int(back[t][state])
        path[t - 1] = state
    return (path >= n_content).astype(np.int8)


class OnlineDecoder:
    """:func:`decode`'s chain, run causally: one decision per step, no traceback.

    Viterbi proper decides step ``t`` only after seeing the whole sequence,
    then traces back -- its answer for 14:05 depends on audio from 14:20, so it
    cannot run live. This keeps the same states, transitions and duration prior
    (nothing new is learned) and reports the state that the best path *so far*
    ends in. It reacts later than the offline traceback, because it can never
    go back and relabel the start of a break; that is the honest live cost, and
    ``train.py`` tunes and scores with this decoder so the report shows it.
    """

    def __init__(self, prior: DurationPrior | None = None) -> None:
        self.prior = prior or DurationPrior()
        self.n_content, n_ad = self.prior.chain_lengths()
        self.total = self.n_content + n_ad
        self._last_content = self.n_content - 1
        self._last_ad = self.total - 1
        pr = self.prior
        self._stay_content = np.log(max(1.0 - pr.step_s / pr.content_mean_s, _EPS))
        self._leave_content = np.log(max(pr.step_s / pr.content_mean_s, _EPS))
        self._stay_ad = np.log(max(1.0 - pr.step_s / pr.ad_mean_s, _EPS))
        self._leave_ad = np.log(max(pr.step_s / pr.ad_mean_s, _EPS))
        self.reset()

    def reset(self) -> None:
        """Forget the past, e.g. after a capture discontinuity."""
        self._delta: np.ndarray | None = None

    def step(self, p_ad: float, usable: bool = True) -> int:
        """1 if the best path so far ends in an ad state."""
        if usable:
            p = min(max(float(p_ad), _EPS), 1.0 - _EPS)
            e_ad, e_content = np.log(p), np.log1p(-p)
        else:
            e_ad = e_content = np.log(0.5)   # a masked step is neutral evidence

        nc, lc, la, total = self.n_content, self._last_content, self._last_ad, self.total
        delta = self._delta
        if delta is None:
            # Start at the end of either chain: no minimum duration at t = 0.
            new = np.full(total, -np.inf)
            new[lc] = e_content + np.log(0.5)
            new[la] = e_ad + np.log(0.5)
        else:
            new = np.empty(total)
            new[0] = e_content + delta[la] + self._leave_ad
            new[1:nc] = e_content + delta[: nc - 1]
            new[lc] = e_content + max(delta[nc - 2], delta[lc] + self._stay_content)
            new[nc] = e_ad + delta[lc] + self._leave_content
            new[nc + 1 :] = e_ad + delta[nc : total - 1]
            new[la] = e_ad + max(delta[total - 2], delta[la] + self._stay_ad)
        # Only differences matter; renormalize so days of streaming cannot
        # drift the log-scores toward -inf.
        new -= new.max()
        self._delta = new
        return int(np.argmax(new) >= nc)


def decode_causal(
    p_ad: np.ndarray,
    prior: DurationPrior | None = None,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """:class:`OnlineDecoder` over a whole array: what the live system decides."""
    p = np.asarray(p_ad, dtype=np.float64)
    out = np.zeros(p.shape[0], dtype=np.int8)
    decoder = OnlineDecoder(prior)
    usable = np.ones(p.shape[0], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    for t in range(p.shape[0]):
        out[t] = decoder.step(p[t], bool(usable[t]))
    return out


def apply_bias(p: np.ndarray, bias: float) -> np.ndarray:
    """Shift the operating point in log-odds space.

    Thresholding the probability *before* the decoder is not monotone in the
    decoded output -- the HMM reasons about the probabilities themselves, so
    clipping them changes the evidence rather than the operating point. A logit
    shift moves the decision boundary while leaving the evidence intact.
    """
    return sigmoid(logit(p) - bias)


@dataclass(frozen=True)
class Hysteresis:
    """Separate on/off thresholds, a confirmation window, and dwell times.

    A single threshold makes a probability hovering near it toggle the TV's
    mute repeatedly, which is far more irritating than either error it is
    trying to avoid.

    ``confirm_*_steps`` is load-bearing and easy to omit. Dwell times alone
    make things *worse*: they do not stop a one-step spike from engaging the
    mute, and then they hold that mistake for ``min_on_steps``, turning a
    single bad step into 15 seconds of muted programme. Requiring the
    condition to persist before switching is what actually suppresses flicker;
    the dwell times only stop oscillation once a switch is justified.
    """

    on: float = 0.65
    off: float = 0.40
    min_on_steps: int = 30     # 15 s: do not mute for less than a short spot
    min_off_steps: int = 20    # 10 s: do not unmute for a blip mid-break
    confirm_on_steps: int = 4  # 2 s above `on` before muting
    confirm_off_steps: int = 4


def decide(
    p: np.ndarray,
    hyst: Hysteresis | None = None,
    *,
    gate: np.ndarray | None = None,
) -> np.ndarray:
    """Final 0/1 mute decision.

    ``gate`` is the fingerprint branch: a truthy entry forces a mute
    immediately, bypassing both the threshold and the dwell time. That is the
    point of a fingerprint -- a match on a known spot is near-certain and
    available within a couple of seconds, long before the classifier has
    enough context to be confident.
    """
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape[0], dtype=np.int8)
    state = OnlineHysteresis(hyst)
    for i in range(p.shape[0]):
        out[i] = state.step(p[i], gate=gate is not None and bool(gate[i]))
    return out


class OnlineHysteresis:
    """:func:`decide`, one step at a time -- the same code path offline and live."""

    def __init__(self, hyst: Hysteresis | None = None) -> None:
        self.hyst = hyst or Hysteresis()
        self.reset()

    def reset(self) -> None:
        self.muted = False
        self._dwell = 0    # steps since the last switch
        self._above = 0    # consecutive steps at or above `on`
        self._below = 0    # consecutive steps below `off`

    def step(self, p: float, *, gate: bool = False) -> int:
        hyst = self.hyst
        self._above = self._above + 1 if p >= hyst.on else 0
        self._below = self._below + 1 if p < hyst.off else 0

        if gate:
            # A fingerprint hit bypasses both the confirmation and the dwell:
            # it is near-certain and arrives before the classifier is ready.
            self.muted, self._dwell = True, 0
        elif self.muted:
            if self._below >= hyst.confirm_off_steps and self._dwell >= hyst.min_on_steps:
                self.muted, self._dwell = False, 0
            else:
                self._dwell += 1
        else:
            if self._above >= hyst.confirm_on_steps and self._dwell >= hyst.min_off_steps:
                self.muted, self._dwell = True, 0
            else:
                self._dwell += 1
        return 1 if self.muted else 0
