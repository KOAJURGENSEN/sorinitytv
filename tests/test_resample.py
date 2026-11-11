"""The resampler must stream without seams and pass 32 kHz through untouched."""

from __future__ import annotations

import numpy as np
import pytest
import soxr

from sorinity.audio.resample import Resampler


def sweep(rate: int, seconds: float = 4.0) -> np.ndarray:
    n = int(rate * seconds)
    t = np.arange(n) / rate
    f = 200 + (0.4 * rate - 200) * t / t[-1]
    return (np.sin(2 * np.pi * f * t) * 12000).astype(np.int16)


def test_passthrough_is_bit_exact_at_32k():
    r = Resampler(32000, 32000)
    assert r.bypass
    block = sweep(32000, 0.5)
    assert np.array_equal(r.process(block), block)
    assert r.flush().size == 0


@pytest.mark.parametrize("in_rate", [48000, 44100, 96000])
def test_streaming_matches_one_shot(in_rate):
    """Random block sizes must give the same audio as resampling the whole
    signal at once — this is what proves filter state survives block seams."""
    signal = sweep(in_rate)
    expected = soxr.resample(signal, in_rate, 32000, quality="HQ")

    rng = np.random.default_rng(0)
    r = Resampler(in_rate, 32000)
    parts = []
    position = 0
    while position < len(signal):
        n = int(rng.integers(1, 9000))
        parts.append(r.process(signal[position : position + n]))
        position += n
    parts.append(r.flush())
    streamed = np.concatenate(parts)

    assert len(streamed) == len(expected)
    diff = np.abs(streamed.astype(np.int32) - expected.astype(np.int32))
    # int16 output rounding differs by at most an LSB or two; a seam would show
    # up as a localized spike far larger than this.
    assert diff.max() <= 2, f"max diff {diff.max()}"


def test_output_length_tracks_the_ratio():
    signal = sweep(48000, 3.0)
    r = Resampler(48000, 32000)
    out = np.concatenate([r.process(signal), r.flush()])
    assert len(out) == pytest.approx(len(signal) * 2 / 3, abs=2)


def test_empty_block_is_safe():
    r = Resampler(48000, 32000)
    assert r.process(np.empty(0, dtype=np.int16)).size == 0
