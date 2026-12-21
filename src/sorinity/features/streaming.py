"""Incremental feature extraction, numerically identical to the offline path.

This is the module that decides whether the live test measures the model that
was actually trained. If streaming features differ from offline ones -- by a
window boundary, by a frame of alignment, by a centred statistic that peeked
forward -- then the offline metrics describe a different system and the live
result is unattributable.

So the design is deliberately boring: keep the same frame grid, keep the same
trailing windows, and prove equality against the offline extractor on real
audio (``tests/test_streaming.py``).

The cost of exactness is a fixed 22 ms: a step's last frame reaches
``n_fft - hop`` samples past the step boundary, so step ``k`` is emitted only
once ``spec.step_end_frame(k)`` samples have arrived. That is a property of the
frame grid, not a modelling choice, and it is reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mfcc as mfcc_mod
from .handcrafted import (
    DEFAULT_BASELINE_S,
    DEFAULT_WINDOWS_S,
    PER_FRAME_NAMES,
    pool_trailing,
    short_time,
)
from .stft import FrameSpec, magnitude, mel_filters, window


@dataclass
class StreamingFeatures:
    """One completed step's worth of features."""

    step: int
    logmel: np.ndarray      # (n_mels,)
    hand: np.ndarray        # (D,)
    #: MFCCs of this step's frames that fall on the subsampling grid
    #: (global frame index % mfcc_subsample == 0), as ``extract`` stores them.
    mfcc_sub: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))


class StreamingExtractor:
    """Feed int16 samples; get one feature vector per completed 0.5 s step.

    History is kept as per-frame descriptors rather than audio: the longest
    window is the 300 s baseline, which is 30 000 frames of 7 floats (under a
    megabyte) instead of 300 s of 32 kHz audio.
    """

    def __init__(
        self,
        spec: FrameSpec | None = None,
        *,
        n_mels: int = 64,
        windows_s: tuple[float, ...] = DEFAULT_WINDOWS_S,
        baseline_s: float = DEFAULT_BASELINE_S,
        n_mfcc: int = mfcc_mod.DEFAULT_N_MFCC,
        mfcc_subsample: int = mfcc_mod.DEFAULT_SUBSAMPLE,
    ) -> None:
        self.spec = spec or FrameSpec()
        self.n_mfcc = n_mfcc
        self.mfcc_subsample = mfcc_subsample
        self._dct = mfcc_mod.dct_matrix(n_mels, n_mfcc)
        self.windows_s = windows_s
        self.baseline_s = baseline_s
        self._window = window(self.spec)
        self._filters = mel_filters(self.spec, n_mels=n_mels)
        self.n_mels = n_mels

        # Audio not yet consumed by the frame grid. Seeded with `overlap`
        # samples so the first step matches the offline extractor's left
        # context (zeros at a run start, the previous segment's tail otherwise).
        self._pending = np.zeros(self.spec.overlap, dtype=np.int16)
        self._history = np.zeros((0, len(PER_FRAME_NAMES)), dtype=np.float32)
        self._emitted = 0
        # The previous step's last magnitude frame: flux at a step's first
        # frame is measured against it, exactly as one long offline pass does.
        self._prev_mag: np.ndarray | None = None
        self._max_history = int(
            np.ceil(max(max(windows_s), baseline_s) * self.spec.frame_rate)
        ) + self.spec.frames_per_step

    def prime(self, carry: np.ndarray) -> None:
        """Seed the left context from the previous segment's final samples."""
        tail = np.asarray(carry[-self.spec.overlap :], dtype=np.int16)
        if tail.shape[0] < self.spec.overlap:
            tail = np.concatenate(
                [np.zeros(self.spec.overlap - tail.shape[0], dtype=np.int16), tail]
            )
        self._pending = tail

    def push(self, samples: np.ndarray) -> list[StreamingFeatures]:
        """Consume samples, returning every step that completed."""
        self._pending = np.concatenate(
            [self._pending, np.asarray(samples, dtype=np.int16)]
        )
        out: list[StreamingFeatures] = []

        # A step needs frames_per_step frames; a frame needs n_fft samples.
        needed = (self.spec.frames_per_step - 1) * self.spec.hop + self.spec.n_fft
        while self._pending.shape[0] >= needed:
            block = self._pending[:needed]
            mag = magnitude(block, self.spec, self._window)
            per_frame, _ = short_time(block, mag, self.spec, prev_mag=self._prev_mag)
            self._prev_mag = mag[self.spec.frames_per_step - 1].copy()

            logmel_frames = np.log(
                mag.astype(np.float32) ** 2 @ self._filters.T + 1e-10
            )
            logmel = logmel_frames[: self.spec.frames_per_step].mean(axis=0)
            first = self._emitted * self.spec.frames_per_step   # global frame index
            offset = (-first) % self.mfcc_subsample
            mfcc_sub = (
                logmel_frames[offset : self.spec.frames_per_step : self.mfcc_subsample]
                @ self._dct.T
            ).astype(np.float32)

            self._history = np.concatenate(
                [self._history, per_frame[: self.spec.frames_per_step]], axis=0
            )
            if self._history.shape[0] > self._max_history:
                self._history = self._history[-self._max_history :]

            hand, _ = pool_trailing(
                self._history,
                spec=self.spec,
                n_steps=self._history.shape[0] // self.spec.frames_per_step,
                windows_s=self.windows_s,
                baseline_s=self.baseline_s,
            )
            out.append(
                StreamingFeatures(
                    step=self._emitted, logmel=logmel, hand=hand[-1], mfcc_sub=mfcc_sub
                )
            )
            self._emitted += 1
            # Advance by one step, keeping `overlap` samples of left context.
            self._pending = self._pending[self.spec.step_frames :]

        return out

    @property
    def names(self) -> list[str]:
        _, labels = pool_trailing(
            np.zeros((self.spec.frames_per_step, len(PER_FRAME_NAMES)), dtype=np.float32),
            spec=self.spec,
            n_steps=1,
            windows_s=self.windows_s,
            baseline_s=self.baseline_s,
        )
        return labels
