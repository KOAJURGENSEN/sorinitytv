"""The forest detector, one 0.5 s step at a time.

Every stage is the *same code* the training report measured, not a
reimplementation: :class:`~sorinity.features.streaming.StreamingExtractor`
(proved equal to the offline extractor), :class:`~sorinity.features.mfcc.StreamingHistogram`
(shares its step rule with :func:`~sorinity.features.mfcc.histogram`), the
exported forest, the stacker, :func:`~sorinity.models.fuse.apply_bias`, the
causal decoder ``train.py`` tunes with, and the hysteresis ``decide`` runs.

Masking mirrors :func:`sorinity.dataset.index.usable_mask`: a step near
fabricated audio emits neutral evidence instead of being believed, because
padded silence is exactly the fake transition a break detector latches onto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..dataset.index import DEFAULT_GUARD_S, DEFAULT_UNKNOWN_GUARD_S
from ..features.mfcc import StreamingHistogram
from ..features.streaming import StreamingExtractor
from ..models import numpy_forest
from ..models.fuse import OnlineDecoder, OnlineHysteresis, apply_bias
from .bundle import BundleError, DetectorBundle


@dataclass(frozen=True)
class StepDecision:
    step: int            # steps since start (or the last reset)
    end_s: float         # stream time this step's audio ends at
    p_forest: float      # raw forest P(ad)
    p_ad: float          # after the stacker and the frozen bias
    ad: int              # causal decoder state
    muted: int           # final decision, after hysteresis
    usable: bool         # False near fabricated audio: evidence was ignored
    p_gru: float | None = None   # raw GRU P(ad), when the GRU branch runs


class GruSource(Protocol):
    """What the detector needs from the GRU branch (``live.gru.GruBranch``)."""

    run_id: str

    def push(self, samples: np.ndarray) -> list[tuple[int, float]]: ...
    def reset(self) -> None: ...


class LiveForestDetector:
    def __init__(self, bundle: DetectorBundle, gru: GruSource | None = None) -> None:
        self.bundle = bundle
        branches = set(bundle.stacker.branches)
        if not branches <= {"rf", "gru"} or "rf" not in branches:
            raise BundleError(f"stacker expects branches {bundle.stacker.branches}; "
                              "only the forest and the GRU run live")
        if bundle.needs_gru:
            if gru is None:
                raise BundleError("this bundle stacks the GRU: pass --gru <dir> "
                                  f"(run {bundle.gru_run_id})")
            if gru.run_id != bundle.gru_run_id:
                raise BundleError(f"GRU run {gru.run_id!r} is not the one the stacker was "
                                  f"fitted against ({bundle.gru_run_id!r})")
        self.gru = gru if bundle.needs_gru else None
        self._gru_ready: dict[int, float] = {}
        self._build()
        names = list(self.extractor.names)
        if names != bundle.hand_names:
            raise BundleError("live handcrafted features differ from the bundle's "
                              "(windows or baseline changed since training)")
        k = 0 if bundle.codebook is None else bundle.codebook.shape[0]
        expected = names + [f"boaw_{i:03d}" for i in range(k)]
        if expected != bundle.feature_names:
            raise BundleError("live feature columns do not match the forest's")
        self.decoder = OnlineDecoder(bundle.prior)
        self.hysteresis = OnlineHysteresis(bundle.hysteresis)

    def _build(self) -> None:
        b = self.bundle
        self.extractor = StreamingExtractor(
            b.spec, n_mels=b.n_mels, n_mfcc=b.n_mfcc, mfcc_subsample=b.mfcc_subsample
        )
        self.histogram = (
            None
            if b.codebook is None or b.codebook.shape[0] == 0
            else StreamingHistogram(
                b.codebook,
                frames_per_step=b.spec.frames_per_step / b.mfcc_subsample,
                window_steps=b.boaw_window_steps,
            )
        )
        self._samples = 0                         # stream samples pushed since reset
        self._bad: list[tuple[int, int]] = []     # [lo, hi) stream samples to mask
        # A run start is a seam: offline masks the first guard_s after it.
        self._mark(0, 0, DEFAULT_GUARD_S)

    def reset(self) -> None:
        """Start over after a capture discontinuity, like a new offline run."""
        self._build()
        self._gru_ready = {}
        if self.gru is not None:
            self.gru.reset()
        self.decoder.reset()
        self.hysteresis.reset()

    def _mark(self, start: int, end: int, guard_s: float) -> None:
        guard = int(guard_s * self.bundle.spec.sample_rate)
        self._bad.append((start - guard, end + guard))

    def note_unmeasured_loss(self) -> None:
        """Audio went missing but nobody knows how much: distrust +/- 15 s."""
        self._mark(self._samples, self._samples, DEFAULT_UNKNOWN_GUARD_S)

    def push(self, samples: np.ndarray, *, fabricated: bool = False) -> list[StepDecision]:
        """Feed 32 kHz int16 mono; get a decision for every step that completed.

        ``fabricated=True`` for padded silence (the capture layer's ``PAD``
        blocks): it keeps the timeline aligned but its steps are masked.
        """
        samples = np.asarray(samples, dtype=np.int16)
        start = self._samples
        self._samples += samples.shape[0]
        if fabricated:
            self._mark(start, self._samples, DEFAULT_GUARD_S)

        spec = self.bundle.spec
        if self.gru is not None:
            # The GRU's step k needs audio up to (k+1)*0.5 s; the forest's needs
            # 22 ms more, so the GRU is always ready first. Pair by step index.
            for step, p in self.gru.push(samples):
                self._gru_ready[step] = p
        out: list[StepDecision] = []
        for feat in self.extractor.push(samples):
            row = feat.hand
            if self.histogram is not None:
                row = np.concatenate([row, self.histogram.push(feat.mfcc_sub)])
            p_forest = float(numpy_forest.predict_proba(self.bundle.forest, row.astype(np.float32))[0])
            inputs = {"rf": np.array([p_forest])}
            p_gru = None
            if self.gru is not None:
                p_gru = self._gru_ready.pop(feat.step, None)
                if p_gru is None:
                    raise RuntimeError(f"GRU has no output for step {feat.step}")
                inputs["gru"] = np.array([p_gru])
            p_stacked = self.bundle.stacker.predict_proba(inputs)
            p_ad = float(apply_bias(p_stacked, self.bundle.bias)[0])

            lo, hi = feat.step * spec.step_frames, (feat.step + 1) * spec.step_frames
            usable = not any(a < hi and b > lo for a, b in self._bad)
            ad = self.decoder.step(p_ad, usable)
            muted = self.hysteresis.step(float(ad))
            out.append(StepDecision(feat.step, hi / spec.sample_rate, p_forest, p_ad,
                                    ad, muted, usable, p_gru))

        if out:   # intervals wholly behind the next step can never matter again
            next_lo = (out[-1].step + 1) * spec.step_frames
            self._bad = [(a, b) for a, b in self._bad if b > next_lo]
        return out
