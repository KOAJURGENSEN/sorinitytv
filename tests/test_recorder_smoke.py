"""The whole pipeline over a synthetic source — no audio hardware required."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from sorinity.config import RecorderConfig
from sorinity.recorder import run

RATE = 32000


def run_synthetic(tmp_path, **kw):
    cfg = RecorderConfig(
        output_dir=tmp_path,
        segment_seconds=kw.pop("segment_seconds", 2.0),
        align_to_hour=kw.pop("align_to_hour", False),
        min_free_gb=0.0,
        max_seconds=kw.pop("max_seconds", 7.0),
        **kw,
    )
    assert run(cfg, synthetic=True) == 0
    return cfg


def test_synthetic_session_produces_contiguous_segments(tmp_path):
    run_synthetic(tmp_path)
    wavs = sorted(tmp_path.glob("*.wav"))
    assert len(wavs) == 4
    assert [sf.info(p).frames for p in wavs] == [RATE * 2, RATE * 2, RATE * 2, RATE]

    cards = [json.loads(p.with_suffix(".json").read_text()) for p in wavs]
    assert [c["contiguous_with_previous"] for c in cards] == [False, True, True, True]
    assert len({c["session_id"] for c in cards}) == 1
    assert [c["complete"] for c in cards] == [True, True, True, False]
    assert all(c["sample_rate"] == RATE and c["channels"] == 1 for c in cards)
    assert all(c["resampled"] is False for c in cards)
    assert list(tmp_path.glob("*.part")) == []


def test_recorded_audio_is_not_silent_and_is_continuous(tmp_path):
    run_synthetic(tmp_path, max_seconds=4.0)
    wavs = sorted(tmp_path.glob("*.wav"))
    audio = np.concatenate([sf.read(p, dtype="int16")[0] for p in wavs])
    assert len(audio) == RATE * 4
    assert np.abs(audio).max() > 1000
    # The synthetic source is a continuous 440 Hz tone at amplitude 12000, so it
    # slews at most 2*pi*440*12000/32000 ~= 1036 per sample. A seam at a segment
    # boundary would be a jump far larger than that.
    slew_bound = 2 * np.pi * 440 * 12000 / RATE
    assert np.abs(np.diff(audio.astype(np.int32))).max() <= slew_bound + 1


def test_each_session_gets_a_fresh_id(tmp_path):
    run_synthetic(tmp_path, max_seconds=2.0)
    run_synthetic(tmp_path, max_seconds=2.0)
    cards = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]
    assert len({c["session_id"] for c in cards}) == 2
    # Every session's first segment breaks contiguity: a restart means a real gap.
    assert sum(1 for c in cards if not c["contiguous_with_previous"]) == 2


def test_default_blocksize_zero_does_not_hang(tmp_path):
    """blocksize=0 means "let the backend choose". Taking it literally gives
    zero-frame blocks and an endless loop, which is how this once hung."""
    from sorinity.audio.capture import SyntheticCapture

    source = SyntheticCapture(total_frames=5000, blocksize=0)
    source.start()
    assert sum(len(b.samples) for b in source.blocks()) == 5000
