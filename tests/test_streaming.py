"""Streaming features must equal offline features, or the live test is a lie.

Masked as a numerical test, this is really a methodology test: if the two paths
disagree, the offline metrics describe a system that was never deployed.
"""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.features.extract import ExtractConfig
from sorinity.features.handcrafted import pool_trailing, short_time
from sorinity.features.stft import FrameSpec, magnitude, mel_filters, window
from sorinity.features.streaming import StreamingExtractor


def _signal(seconds: float, spec: FrameSpec, seed: int = 0) -> np.ndarray:
    """Broadband and non-stationary, so the statistics are not degenerate."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * spec.sample_rate)) / spec.sample_rate
    sweep = np.sin(2 * np.pi * (200 + 600 * t / max(seconds, 1e-9)) * t)
    envelope = 0.3 + 0.7 * (np.sin(2 * np.pi * 0.05 * t) > 0)   # loudness regimes
    return ((0.4 * sweep * envelope + 0.05 * rng.standard_normal(t.size)) * 18000).astype(
        np.int16
    )


def _offline(x: np.ndarray, spec: FrameSpec, n_mels: int = 64):
    """The offline path, run on `overlap`-padded audio exactly as extract does."""
    padded = np.concatenate([np.zeros(spec.overlap, dtype=np.int16), x])
    mag = magnitude(padded, spec, window(spec))
    whole = (mag.shape[0] // spec.frames_per_step) * spec.frames_per_step
    mag = mag[:whole]
    filters = mel_filters(spec, n_mels=n_mels)
    logmel_frames = np.log(mag.astype(np.float32) ** 2 @ filters.T + 1e-10)
    logmel = logmel_frames.reshape(-1, spec.frames_per_step, n_mels).mean(axis=1)
    per_frame, names = short_time(padded, mag, spec)
    hand, _ = pool_trailing(
        per_frame, spec=spec, n_steps=logmel.shape[0], names=names
    )
    return logmel, hand


@pytest.mark.parametrize("chunk", [320, 1024, 4096, 16000, 50021])
def test_streaming_equals_offline_for_any_chunk_size(chunk):
    """Arbitrary chunk boundaries must not shift the frame grid.

    PortAudio hands over whatever block size the device sustains, so a chunking
    assumption here would be a bug that only appears on real hardware. 50021 is
    deliberately coprime with the step size.
    """
    spec = FrameSpec()
    x = _signal(90.0, spec)
    logmel_off, hand_off = _offline(x, spec)

    extractor = StreamingExtractor(spec)
    logmel_on, hand_on = [], []
    for start in range(0, x.shape[0], chunk):
        for step in extractor.push(x[start : start + chunk]):
            logmel_on.append(step.logmel)
            hand_on.append(step.hand)

    n = min(len(logmel_on), logmel_off.shape[0])
    assert n > 100, "the test signal should produce plenty of steps"
    assert np.allclose(np.array(logmel_on[:n]), logmel_off[:n], atol=1e-4)
    assert np.allclose(np.array(hand_on[:n]), hand_off[:n], atol=1e-3)


def test_streaming_never_looks_ahead():
    """Truncating the future must not change an already-emitted step.

    This is the causality proof. A centred window would fail it, and a centred
    window is exactly how offline metrics come to beat live performance.
    """
    spec = FrameSpec()
    x = _signal(60.0, spec, seed=3)

    full = StreamingExtractor(spec)
    emitted_full = [s.hand for chunk in [x] for s in full.push(chunk)]

    half = StreamingExtractor(spec)
    cut = x.shape[0] // 2
    emitted_half = [s.hand for s in half.push(x[:cut])]

    n = len(emitted_half)
    assert n > 50
    assert np.allclose(np.array(emitted_full[:n]), np.array(emitted_half), atol=1e-6)


def test_names_match_the_offline_block():
    spec = FrameSpec()
    extractor = StreamingExtractor(spec)
    _, hand_off = _offline(_signal(20.0, spec), spec)
    assert len(extractor.names) == hand_off.shape[1]
