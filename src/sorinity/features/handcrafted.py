"""The Valadao-style handcrafted block, plus the loudness features it omits.

Six per-frame descriptors from the commercial-detection literature -- short-time
energy, zero-crossing rate, spectral centroid, spectral roll-off, spectral flux
and fundamental frequency -- summarized as trailing mean and standard deviation
over two window lengths.

Two deliberate departures from the published recipe:

* **A loudness and crest-factor block is added.** Commercials are mastered hot
  and heavily limited, so their short-term loudness *variance* and crest factor
  are both markedly lower than programme audio. That is arguably the strongest
  single audio cue for an ad break and it is absent from the usual feature list.

* **Every window is trailing, never centred.** A centred window would let
  offline metrics quietly beat live performance and would make any reported
  latency fiction. There is no centred option here on purpose.

The published work also segments on *video shots*, which audio alone cannot
recover; fixed steps are used instead, so the pooled statistics do not mean
quite the same thing as they do in the paper.
"""

from __future__ import annotations

import numpy as np

from .stft import FrameSpec

#: Trailing window lengths. 4 s captures a spot's internal texture; 20 s is long
#: enough to characterize the break as a regime without smearing past its edge.
DEFAULT_WINDOWS_S = (4.0, 20.0)

#: Baseline window for the contrast features: long enough to span a programme
#: segment, so it reads as "the show around here" rather than "this break".
DEFAULT_BASELINE_S = 300.0

#: Energy floor so log of a digital-silence frame stays finite.
_EPS = 1e-10

#: F0 search range: speech and most music fundamentals.
F0_MIN_HZ = 50.0
F0_MAX_HZ = 500.0

PER_FRAME_NAMES = (
    "energy_db",     # short-time energy, dBFS
    "zcr",           # zero crossings per sample
    "centroid_hz",
    "rolloff_hz",
    "flux",
    "f0_hz",
    "crest_db",      # peak / RMS, the limiting signature
)


def short_time(
    block: np.ndarray,
    mag: np.ndarray,
    spec: FrameSpec,
    *,
    prev_mag: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """``(n_frames, 7)`` per-frame descriptors, float32.

    ``block`` is the int16 audio the magnitudes came from -- ZCR and the crest
    factor need the waveform, everything else is spectral.

    ``prev_mag`` is the magnitude frame immediately before ``mag[0]``. Flux is
    a frame-to-frame difference, so without it the first frame reads as "no
    change" (flux 0). The streaming extractor calls this once per 0.5 s step
    and must pass it, or every step starts with a fake flux of 0.
    """
    n = mag.shape[0]
    if n == 0:
        return np.empty((0, len(PER_FRAME_NAMES)), dtype=np.float32), PER_FRAME_NAMES

    from .stft import frames as _frames

    fr = _frames(block, spec)[:n].astype(np.float32) * (1.0 / 32768.0)
    power = mag.astype(np.float64) ** 2
    total = power.sum(axis=1) + _EPS
    bin_hz = np.linspace(0.0, spec.sample_rate / 2.0, spec.n_bins)

    energy = fr.astype(np.float64) ** 2
    rms = np.sqrt(energy.mean(axis=1) + _EPS)
    peak = np.abs(fr).max(axis=1) + _EPS

    out = np.empty((n, len(PER_FRAME_NAMES)), dtype=np.float32)
    out[:, 0] = 20.0 * np.log10(rms)
    out[:, 1] = np.mean(np.abs(np.diff(np.signbit(fr), axis=1)), axis=1)
    out[:, 2] = (power * bin_hz).sum(axis=1) / total

    # Roll-off: the frequency below which 85% of the energy sits. argmax on the
    # boolean picks the first bin crossing the threshold.
    cumulative = np.cumsum(power, axis=1)
    out[:, 3] = bin_hz[np.argmax(cumulative >= 0.85 * total[:, None], axis=1)]

    # Flux: rectified L2 of the frame-to-frame change. Rectifying matters --
    # an onset and an offset are not the same event for a boundary detector.
    before = mag[:1] if prev_mag is None else np.asarray(prev_mag, dtype=mag.dtype).reshape(1, -1)
    diff = np.diff(mag, axis=0, prepend=before)
    out[:, 4] = np.sqrt((np.maximum(diff, 0.0) ** 2).sum(axis=1))

    out[:, 5] = _f0(fr, spec)
    out[:, 6] = 20.0 * np.log10(peak / rms)
    return out, PER_FRAME_NAMES


def _f0(fr: np.ndarray, spec: FrameSpec) -> np.ndarray:
    """Autocorrelation F0 via FFT, 0 where no lag beats the voicing threshold.

    Returning 0 rather than NaN for unvoiced frames is deliberate: the pooled
    mean then doubles as a voiced-fraction proxy, which is informative in
    itself -- continuous music beds read very differently from sparse dialogue.
    """
    n = fr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    size = 1 << int(np.ceil(np.log2(2 * fr.shape[1])))
    spectrum = np.fft.rfft(fr - fr.mean(axis=1, keepdims=True), n=size, axis=1)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, n=size, axis=1)

    lag_min = max(int(spec.sample_rate / F0_MAX_HZ), 1)
    lag_max = min(int(spec.sample_rate / F0_MIN_HZ), fr.shape[1] - 1)
    if lag_max <= lag_min:
        return np.zeros(n, dtype=np.float32)

    span = acf[:, lag_min:lag_max]
    best = np.argmax(span, axis=1)
    peak = span[np.arange(n), best]
    zero_lag = acf[:, 0] + _EPS
    voiced = (peak / zero_lag) > 0.3
    return np.where(voiced, spec.sample_rate / (best + lag_min), 0.0).astype(np.float32)


def _trailing_mean_std(
    values: np.ndarray, *, win_frames: int, at: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std over the ``win_frames`` ending at each index in ``at``.

    Cumulative sums make this O(1) per output instead of O(window), which is
    what keeps a 20 s window affordable at two outputs per second. float64
    throughout: a float32 cumsum over ~360 000 frames loses real precision.
    """
    padded = np.concatenate([np.zeros(1), np.cumsum(values, dtype=np.float64)])
    padded_sq = np.concatenate([np.zeros(1), np.cumsum(values**2, dtype=np.float64)])

    hi = at + 1
    lo = np.maximum(hi - win_frames, 0)
    count = (hi - lo).astype(np.float64)

    mean = (padded[hi] - padded[lo]) / count
    mean_sq = (padded_sq[hi] - padded_sq[lo]) / count
    # E[x^2] - E[x]^2 can go slightly negative on constant input.
    return mean, np.sqrt(np.maximum(mean_sq - mean**2, 0.0))


def pool_trailing(
    per_frame: np.ndarray,
    *,
    spec: FrameSpec,
    n_steps: int,
    windows_s: tuple[float, ...] = DEFAULT_WINDOWS_S,
    names: tuple[str, ...] = PER_FRAME_NAMES,
    baseline_s: float = DEFAULT_BASELINE_S,
) -> tuple[np.ndarray, list[str]]:
    """Trailing statistics, absolute and **relative to a long baseline**.

    Step ``k`` is summarized over windows *ending at its last frame*, so no
    output depends on audio the live system would not yet have.

    The ``_vs_`` contrast columns are the ones that generalize. Absolute
    loudness is channel-specific -- every network masters to its own level, so
    a threshold learned on one channel is meaningless on the next, which shows
    up directly as a collapsed held-out score. Subtracting a 5-minute trailing
    baseline asks the question a person actually asks: *did this just get
    louder and flatter than the programme around it?* That is channel-invariant
    by construction, and it stays causal because the baseline is trailing too.
    """
    at = (np.arange(n_steps) + 1) * spec.frames_per_step - 1
    at = np.clip(at, 0, max(per_frame.shape[0] - 1, 0))

    columns: list[np.ndarray] = []
    labels: list[str] = []
    means: dict[tuple[str, float], np.ndarray] = {}

    for window_s in windows_s:
        win_frames = max(int(round(window_s * spec.frame_rate)), 1)
        for index, name in enumerate(names):
            mean, std = _trailing_mean_std(
                per_frame[:, index].astype(np.float64), win_frames=win_frames, at=at
            )
            means[(name, window_s)] = mean
            columns += [mean, std]
            labels += [f"{name}_mean_{window_s:g}s", f"{name}_std_{window_s:g}s"]

    if baseline_s and columns:
        base_frames = max(int(round(baseline_s * spec.frame_rate)), 1)
        for index, name in enumerate(names):
            baseline, baseline_std = _trailing_mean_std(
                per_frame[:, index].astype(np.float64), win_frames=base_frames, at=at
            )
            for window_s in windows_s:
                columns.append(means[(name, window_s)] - baseline)
                labels.append(f"{name}_{window_s:g}s_vs_{baseline_s:g}s")
            # How much flatter than usual: the limiting signature, relatively.
            columns.append(baseline_std)
            labels.append(f"{name}_std_{baseline_s:g}s")

    if not columns:
        return np.zeros((n_steps, 0), dtype=np.float32), labels
    return np.stack(columns, axis=1).astype(np.float32), labels
