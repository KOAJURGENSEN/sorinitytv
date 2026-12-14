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

    Plain numpy Lloyd's algorithm with k-means++ seeding -- a few hundred
    thousand 20-dimensional points converge in under a second, and avoiding
    sklearn here keeps the Jetson's install untouched.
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

    for _ in range(iters):
        assignment = _nearest(x, centres)
        moved = False
        for i in range(k):
            members = x[assignment == i]
            if members.shape[0]:
                new = members.mean(axis=0)
                moved |= not np.allclose(new, centres[i])
                centres[i] = new
        if not moved:
            break
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Assign each row of ``x`` to its nearest centre, in chunks.

    ``|x|^2`` is constant per row and drops out of the argmin, so only the
    cross term and the centre norms are needed.
    """
    out = np.empty(x.shape[0], dtype=np.int32)
    centre_norm = (centres**2).sum(axis=1)
    for start in range(0, x.shape[0], 8192):
        chunk = x[start : start + 8192]
        out[start : start + 8192] = np.argmin(
            centre_norm[None, :] - 2.0 * (chunk @ centres.T), axis=1
        )
    return out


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
    frames at or before it.
    """
    k = codebook.shape[0]
    if k == 0 or mfcc_sub.shape[0] == 0:
        return np.zeros((n_steps, k), dtype=np.float32)

    words = _nearest(mfcc_sub.astype(np.float32), codebook)
    # Cumulative per-word counts over subsampled frames, so a window is a
    # difference of two rows rather than a recount.
    onehot = np.zeros((words.shape[0] + 1, k), dtype=np.float32)
    onehot[np.arange(words.shape[0]) + 1, words] = 1.0
    cumulative = np.cumsum(onehot, axis=0)

    ends = np.clip(
        ((np.arange(n_steps) + 1) * frames_per_step).astype(int), 0, words.shape[0]
    )
    starts = np.clip(ends - int(window_steps * frames_per_step), 0, words.shape[0])
    counts = cumulative[ends] - cumulative[starts]
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
