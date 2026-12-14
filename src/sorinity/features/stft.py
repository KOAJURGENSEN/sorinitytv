"""One STFT pass, shared by everything downstream.

Mel, the handcrafted features, the MFCCs and the fingerprint words are all
derived from a single magnitude array. That sharing is why extraction runs at
a few hundred times realtime in plain numpy, with no GPU and no new
dependencies -- which in turn is why this module can run unchanged on the
Jetson, where the audio already lives.

**The frame grid is causal by construction.** Frames march from sample 0 with a
fixed hop and are assigned to steps in blocks of ``frames_per_step``; nothing
is centred. A step's last frame does reach ``n_fft - hop`` samples past the
step boundary (704 samples, 22 ms), so a streaming consumer emits step ``k``
only once ``step_end_frame(k)`` samples have arrived. That makes the streaming
and offline paths produce identical numbers, which is the property the live
test depends on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf

from ..config import SAMPLE_RATE


@dataclass(frozen=True)
class FrameSpec:
    """Framing geometry. ``step_s`` is the grid every model works on.

    The defaults divide an hour exactly -- 16 000 frames and 50 STFT frames per
    step, 7 200 steps per segment -- so per-segment features concatenate across
    a contiguous run with no half-step drift.
    """

    sample_rate: int = SAMPLE_RATE
    n_fft: int = 1024          # 32 ms
    hop: int = 320             # 10 ms
    step_s: float = 0.5

    @property
    def frames_per_step(self) -> int:
        return int(round(self.step_s * self.sample_rate / self.hop))

    @property
    def step_frames(self) -> int:
        return int(round(self.step_s * self.sample_rate))

    @property
    def overlap(self) -> int:
        """Samples a block must share with the next one to lose no frame."""
        return self.n_fft - self.hop

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop

    def step_end_frame(self, step: int) -> int:
        """Last sample needed before step ``step`` can be emitted."""
        return step * self.step_frames + (self.frames_per_step - 1) * self.hop + self.n_fft

    def n_frames(self, n_samples: int) -> int:
        if n_samples < self.n_fft:
            return 0
        return 1 + (n_samples - self.n_fft) // self.hop

    def n_steps(self, n_samples: int) -> int:
        """Whole steps only; a partial trailing step is dropped, not padded."""
        return max(0, self.n_frames(n_samples) // self.frames_per_step)


def frames(x: np.ndarray, spec: FrameSpec) -> np.ndarray:
    """``(n_frames, n_fft)`` strided view -- no copy, so this is nearly free."""
    n = spec.n_frames(len(x))
    if n == 0:
        return np.empty((0, spec.n_fft), dtype=x.dtype)
    return np.lib.stride_tricks.as_strided(
        x,
        shape=(n, spec.n_fft),
        strides=(x.strides[0] * spec.hop, x.strides[0]),
        writeable=False,
    )


def window(spec: FrameSpec) -> np.ndarray:
    """Periodic Hann, matching what every STFT implementation assumes."""
    return np.hanning(spec.n_fft + 1)[:-1].astype(np.float32)


def magnitude(block: np.ndarray, spec: FrameSpec, win: np.ndarray) -> np.ndarray:
    """``(n_frames, n_bins)`` magnitude spectrogram, float32.

    Input is int16 as stored; it is scaled to [-1, 1) so energies are in dBFS
    and comparable across segments.
    """
    fr = frames(block, spec)
    if fr.shape[0] == 0:
        return np.empty((0, spec.n_bins), dtype=np.float32)
    scaled = fr.astype(np.float32) * (1.0 / 32768.0)
    return np.abs(np.fft.rfft(scaled * win, axis=1)).astype(np.float32)


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filters(
    spec: FrameSpec, *, n_mels: int = 64, fmin: float = 50.0, fmax: float | None = None
) -> np.ndarray:
    """``(n_mels, n_bins)`` triangular filterbank, area-normalized rows.

    ``fmax`` defaults just under Nyquist. 14 kHz would also be defensible, but
    broadcast audio carries real energy up there and we are not matching a
    pretrained frontend here.
    """
    fmax = fmax if fmax is not None else spec.sample_rate / 2.0
    bin_hz = np.linspace(0.0, spec.sample_rate / 2.0, spec.n_bins)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))

    fb = np.zeros((n_mels, spec.n_bins), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        rising = (bin_hz >= lo) & (bin_hz <= mid)
        falling = (bin_hz > mid) & (bin_hz <= hi)
        if mid > lo:
            fb[i, rising] = (bin_hz[rising] - lo) / (mid - lo)
        if hi > mid:
            fb[i, falling] = (hi - bin_hz[falling]) / (hi - mid)
        total = fb[i].sum()
        if total > 0:
            fb[i] /= total
    return fb


def iter_blocks(
    path: Path, spec: FrameSpec, *, block_steps: int = 600
) -> Iterator[np.ndarray]:
    """Read a segment in overlapping int16 blocks.

    ``overlap=spec.overlap`` is what keeps a frame from being lost at a block
    seam; getting it wrong is a silent misalignment that only shows up as a
    model that works offline and not live.
    """
    size = block_steps * spec.step_frames + spec.overlap
    for block in sf.blocks(
        str(path), blocksize=size, overlap=spec.overlap, dtype="int16", always_2d=False
    ):
        if len(block) >= spec.n_fft:
            yield np.ascontiguousarray(block)
