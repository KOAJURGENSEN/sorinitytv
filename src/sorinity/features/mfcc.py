"""MFCCs, and the bag-of-audio-words built on them.

The published recipe uses a 4 000-word codebook. That is far too large here:
six labelled hours is ~43 000 correlated steps but only ~50 *independent* ad
breaks, so a 4 000-dimensional histogram would memorize rather than generalize.
``DEFAULT_CODEBOOK_SIZE`` is set accordingly.

Frames are subsampled before storage so the codebook stays a train-time,
per-fold decision -- fitting it over all channels would be transductive leakage
into the held-out channel.
"""

from __future__ import annotations

import numpy as np

from .stft import FrameSpec

DEFAULT_N_MFCC = 20
#: Keep every 4th frame: 25 Hz is plenty to characterize timbre over seconds.
DEFAULT_SUBSAMPLE = 4
DEFAULT_CODEBOOK_SIZE = 192

_EPS = 1e-10


def dct_matrix(n_mels: int, n_mfcc: int) -> np.ndarray:
    """Orthonormal DCT-II, ``(n_mfcc, n_mels)``."""
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(n_mels)[None, :]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    basis *= np.sqrt(2.0 / n_mels)
    basis[0] /= np.sqrt(2.0)
    return basis.astype(np.float32)


def mfcc(logmel_frames: np.ndarray, *, n_mfcc: int = DEFAULT_N_MFCC) -> np.ndarray:
    """``(n_frames, n_mfcc)`` from per-frame log-mel energies."""
    if logmel_frames.shape[0] == 0:
        return np.empty((0, n_mfcc), dtype=np.float32)
    basis = dct_matrix(logmel_frames.shape[1], n_mfcc)
    return (logmel_frames @ basis.T).astype(np.float32)


def fit_codebook(
    mfcc_frames: np.ndarray,
    *,
    k: int = DEFAULT_CODEBOOK_SIZE,
    iters: int = 25,
    sample: int = 200_000,
    seed: int = 0,
) -> np.ndarray:
    """k-means codebook, ``(k, n_mfcc)``.

    Plain numpy Lloyd's algorithm with k-means++ seeding, avoiding sklearn so
    the Jetson's install stays untouched. The centre update is one bincount per
    dimension rather than a Python loop over clusters, which was the single
    slowest step of training (~45 s per fold).
    """
    rng = np.random.default_rng(seed)
    x = mfcc_frames.astype(np.float32)
    if x.shape[0] > sample:
        x = x[rng.choice(x.shape[0], sample, replace=False)]
    k = min(k, x.shape[0])
    if k == 0:
        return np.zeros((0, mfcc_frames.shape[1]), dtype=np.float32)

    # k-means++: spread the initial centres by squared distance.
    centres = np.empty((k, x.shape[1]), dtype=np.float32)
    centres[0] = x[rng.integers(x.shape[0])]
    closest = ((x - centres[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        total = closest.sum()
        probs = closest / total if total > 0 else None
        centres[i] = x[rng.choice(x.shape[0], p=probs)]
        closest = np.minimum(closest, ((x - centres[i]) ** 2).sum(axis=1))

    x64 = x.astype(np.float64)
    for _ in range(iters):
        assignment = _nearest(x, centres)
        counts = np.bincount(assignment, minlength=k)
        sums = np.stack(
            [np.bincount(assignment, weights=x64[:, d], minlength=k) for d in range(x.shape[1])],
            axis=1,
        )
        new = centres.copy()
        filled = counts > 0          # an empty cluster keeps its centre
        new[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)
        moved = not np.allclose(new, centres)
        centres = new
        if not moved:
            break
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Assign each row of ``x`` to its nearest centre, in chunks.

    ``|x|^2`` is constant per row and drops out of the argmin, so only the
    cross term and the centre norms are needed. float64, so that the batch
    (offline) and one-step-at-a-time (live) paths cannot pick different words
    on a near-tie through float32 rounding differences between BLAS kernels.
    """
    x = np.asarray(x, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64)
    out = np.empty(x.shape[0], dtype=np.int32)
    centre_norm = (c**2).sum(axis=1)
    for start in range(0, x.shape[0], 8192):
        chunk = x[start : start + 8192]
        out[start : start + 8192] = np.argmin(centre_norm[None, :] - 2.0 * (chunk @ c.T), axis=1)
    return out


def step_end(step: int | np.ndarray, frames_per_step: float) -> int | np.ndarray:
    """Exclusive end (in subsampled frames) of the words counted for ``step``.

    The one place the frame-to-step rule lives: :func:`histogram` and
    :class:`StreamingHistogram` both use it, which is what makes them agree.
    """
    return np.floor((np.asarray(step) + 1) * frames_per_step).astype(np.int64)


def _check_window(frames_per_step: float, window_steps: int) -> None:
    # The window is counted in whole steps. That equals the original
    # frame-count window (int(window_steps * frames_per_step) frames) exactly
    # when the product is an integer -- 40 * 12.5 = 500 at the defaults.
    span = window_steps * frames_per_step
    if abs(span - round(span)) > 1e-9:
        raise ValueError(
            f"window_steps * frames_per_step must be whole frames; got {span}"
        )


def histogram(
    mfcc_sub: np.ndarray,
    codebook: np.ndarray,
    *,
    n_steps: int,
    frames_per_step: float,
    window_steps: int,
) -> np.ndarray:
    """``(n_steps, k)`` L1-normalized trailing word histograms.

    Trailing, like every other window here: step ``k`` counts only words from
    frames at or before it. Words are counted per step first and the window is
    then a difference of two cumulative rows *over steps*, ~12x less work than
    doing it per frame, and the same arithmetic the live path does one step at
    a time.
    """
    k = codebook.shape[0]
    if k == 0 or mfcc_sub.shape[0] == 0 or n_steps == 0:
        return np.zeros((n_steps, k), dtype=np.float32)
    _check_window(frames_per_step, window_steps)

    words = _nearest(mfcc_sub, codebook)
    ends = np.clip(step_end(np.arange(n_steps), frames_per_step), 0, words.shape[0])
    # Step of each frame: the first step whose end lies beyond it. Frames past
    # the last step's end belong to no step and are dropped.
    owner = np.searchsorted(ends, np.arange(words.shape[0]), side="right")
    keep = owner < n_steps
    per_step = np.bincount(
        owner[keep] * k + words[keep], minlength=n_steps * k
    ).reshape(n_steps, k)

    cumulative = np.zeros((n_steps + 1, k), dtype=np.int64)
    np.cumsum(per_step, axis=0, out=cumulative[1:])
    hi = np.arange(n_steps) + 1
    lo = np.maximum(hi - window_steps, 0)
    counts = (cumulative[hi] - cumulative[lo]).astype(np.float32)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), np.float32(1.0))


class StreamingHistogram:
    """:func:`histogram`, one step at a time, for the live detector.

    Feed each step's subsampled MFCC frames as the extractor produces them;
    get that step's histogram row back. Keeps only a ``window_steps`` ring of
    per-step counts (40 x 192 integers) plus the few words that straddle a
    step boundary.
    """

    def __init__(self, codebook: np.ndarray, *, frames_per_step: float, window_steps: int) -> None:
        _check_window(frames_per_step, window_steps)
        self.codebook = np.asarray(codebook, dtype=np.float32)
        self.k = self.codebook.shape[0]
        self.frames_per_step = frames_per_step
        self.window_steps = window_steps
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._consumed = 0                         # subsampled frames assigned to steps
        self._pending = np.zeros(0, dtype=np.int32)  # words not yet assigned
        self._ring = np.zeros((self.window_steps, self.k), dtype=np.int64)
        self._total = np.zeros(self.k, dtype=np.int64)

    def push(self, mfcc_frames: np.ndarray) -> np.ndarray:
        """Words for the frames that arrived with this step -> its ``(k,)`` row."""
        if mfcc_frames.shape[0]:
            words = _nearest(mfcc_frames, self.codebook)
            self._pending = np.concatenate([self._pending, words])
        end = int(step_end(self._step, self.frames_per_step))
        take = end - self._consumed
        if take > self._pending.shape[0]:
            raise RuntimeError(
                f"step {self._step} needs words up to frame {end}, have "
                f"{self._consumed + self._pending.shape[0]}: frames arrived out of step"
            )
        counts = np.bincount(self._pending[:take], minlength=self.k)
        self._pending = self._pending[take:]
        self._consumed = end

        slot = self._step % self.window_steps
        self._total += counts - self._ring[slot]
        self._ring[slot] = counts
        self._step += 1

        row = self._total.astype(np.float32)
        return row / max(row.sum(dtype=np.float32), np.float32(1.0))
