"""A hard kill leaves good audio behind a wrong header. Repair recovers it."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from sorinity.wavrepair import NotARiffWave, repair_orphans, repair_wav

RATE = 32000


def abandoned_part(tmp_path, frames: int = RATE * 3, *, flush: bool = False):
    """A .wav.part written but never closed, as kill -9 would leave it."""
    path = tmp_path / "2026-11-10_19-00-00.wav.part"
    handle = sf.SoundFile(path, mode="w", samplerate=RATE, channels=1, format="WAV", subtype="PCM_16")
    data = (np.arange(frames) % 20000 - 10000).astype(np.int16)
    handle.write(data)
    if flush:
        handle.flush()
    (tmp_path / "2026-11-10_19-00-00.json").write_text(
        json.dumps({"session_id": "s", "frames": 999, "complete": True, "repaired": False})
    )
    return path, data, handle


def test_repair_recovers_every_sample_and_promotes_the_part(tmp_path):
    path, data, _handle = abandoned_part(tmp_path)
    result = repair_wav(path)

    assert result.path == tmp_path / "2026-11-10_19-00-00.wav"
    assert result.frames == len(data)
    assert result.duration_s == pytest.approx(len(data) / RATE)
    assert np.array_equal(sf.read(result.path, dtype="int16")[0], data)
    assert list(tmp_path.glob("*.part")) == []


def test_repair_trims_a_partial_trailing_frame(tmp_path):
    path, data, _handle = abandoned_part(tmp_path)
    with open(path, "ab") as fh:
        fh.write(b"\x01")  # half a frame, from a kill mid-write
    result = repair_wav(path)
    assert result.trimmed_bytes == 1
    assert result.frames == len(data)
    assert np.array_equal(sf.read(result.path, dtype="int16")[0], data)


def test_repair_marks_the_sidecar(tmp_path):
    path, data, _handle = abandoned_part(tmp_path)
    result = repair_wav(path)
    card = json.loads(result.path.with_suffix(".json").read_text())
    assert card["complete"] is False
    assert card["repaired"] is True
    assert card["frames"] == len(data)
    assert card["session_id"] == "s"  # pre-existing metadata survives


def test_empty_part_is_removed(tmp_path):
    path, _data, _handle = abandoned_part(tmp_path, frames=0)
    result = repair_wav(path)
    assert result.removed is True
    assert list(tmp_path.glob("*.wav")) == []
    assert list(tmp_path.glob("*.json")) == []


def test_repair_orphans_sweeps_a_directory(tmp_path):
    path, data, _handle = abandoned_part(tmp_path)
    results = repair_orphans(tmp_path)
    assert [r.frames for r in results] == [len(data)]
    assert list(tmp_path.glob("*.part")) == []


def test_non_wav_is_rejected(tmp_path):
    junk = tmp_path / "x.wav.part"
    junk.write_bytes(b"not a wav at all")
    with pytest.raises(NotARiffWave):
        repair_wav(junk)
    # The directory sweep logs and moves on rather than dying.
    assert repair_orphans(tmp_path) == []


def test_repair_preserves_the_provisional_sidecar_provenance(tmp_path):
    """The crash path end to end: a segment killed mid-write keeps its start
    time and session, and repair only corrects the length."""
    from conftest import FakeClock

    from sorinity.audio.segmenter import SegmentWriter

    writer = SegmentWriter(
        tmp_path, segment_frames=RATE * 3600, clock=FakeClock(), session_id="sess-crash",
        capture_info={"capture_device": "USB PnP (hw:1,0)", "capture_rate": 48000, "resampled": True},
    )
    writer.write((np.arange(RATE) % 20000 - 10000).astype(np.int16))
    # No close(): simulate kill -9, leaving the .part and provisional sidecar.

    results = repair_orphans(tmp_path)
    assert len(results) == 1
    card = json.loads(results[0].path.with_suffix(".json").read_text())
    assert card["session_id"] == "sess-crash"
    assert card["capture_device"] == "USB PnP (hw:1,0)"
    assert card["start_local"].startswith("2026-11-10T18:37:05")
    assert card["frames"] == RATE
    assert card["complete"] is False and card["repaired"] is True
