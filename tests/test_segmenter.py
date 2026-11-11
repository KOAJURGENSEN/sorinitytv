"""Segmentation invariants: gapless, sample-exact, honestly labelled."""

from __future__ import annotations

import json

from datetime import datetime

import numpy as np
import pytest
import soundfile as sf
from conftest import TZ, FakeClock

from sorinity.audio.segmenter import DiskSpaceExhausted, SegmentWriter

RATE = 32000
SEG = 2.0  # seconds; 64000 frames
SEG_FRAMES = int(RATE * SEG)


def ramp(n: int) -> np.ndarray:
    """Distinct-valued audio, so a lost or duplicated sample is detectable."""
    return (np.arange(n) % 20000 - 10000).astype(np.int16)


def make_writer(tmp_path, clock, **kw):
    kw.setdefault("segment_frames", SEG_FRAMES)
    kw.setdefault("align_to_hour", False)
    return SegmentWriter(tmp_path, clock=clock, **kw)


def read_all(tmp_path) -> np.ndarray:
    wavs = sorted(tmp_path.glob("*.wav"))
    return np.concatenate([sf.read(p, dtype="int16")[0] for p in wavs])


def sidecars(tmp_path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]


def feed_in_blocks(writer, data, sizes, clock=None):
    position = 0
    sizes = list(sizes)
    i = 0
    while position < len(data):
        n = min(sizes[i % len(sizes)], len(data) - position)
        writer.write(data[position : position + n])
        if clock is not None:
            clock.advance(n / RATE)
        position += n
        i += 1


def test_segments_are_gapless_and_sample_exact(tmp_path, clock):
    """The core promise: awkward block sizes, and the concatenation of every
    file still reproduces the input sample for sample."""
    writer = make_writer(tmp_path, clock)
    data = ramp(int(RATE * 7))
    feed_in_blocks(writer, data, [7919, 3001, 1, 6007, 4999], clock)
    writer.close()

    assert np.array_equal(read_all(tmp_path), data)
    full = sorted(tmp_path.glob("*.wav"))[:-1]
    assert all(sf.info(p).frames == SEG_FRAMES for p in full)


def test_single_sample_blocks_still_rotate_exactly(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    data = ramp(SEG_FRAMES * 2 + 5)
    for i in range(len(data)):
        writer.write(data[i : i + 1])
    writer.close()
    assert np.array_equal(read_all(tmp_path), data)
    assert [sf.info(p).frames for p in sorted(tmp_path.glob("*.wav"))] == [
        SEG_FRAMES, SEG_FRAMES, 5,
    ]


def test_filenames_come_from_the_wall_clock(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    feed_in_blocks(writer, ramp(SEG_FRAMES * 3), [SEG_FRAMES], clock)
    writer.close()
    names = [p.stem for p in sorted(tmp_path.glob("*.wav"))]
    assert names == ["2026-11-10_18-37-05", "2026-11-10_18-37-07", "2026-11-10_18-37-09"]


def test_hour_alignment_shortens_only_the_first_segment(tmp_path):
    """Start at 18:37:04.5. That is 2224.5 s into the hour, and 2224.5 % 2 = 0.5,
    so the next 2 s boundary is 1.5 s away: the first file is 1.5 s and every
    later one starts on a boundary."""
    clock = FakeClock(datetime(2026, 11, 10, 18, 37, 4, 500000, tzinfo=TZ))
    writer = make_writer(tmp_path, clock, align_to_hour=True)
    feed_in_blocks(writer, ramp(int(RATE * 6)), [1000], clock)
    writer.close()

    frames = [sf.info(p).frames for p in sorted(tmp_path.glob("*.wav"))]
    assert frames[0] == int(1.5 * RATE)
    assert frames[1:3] == [SEG_FRAMES, SEG_FRAMES]
    cards = sidecars(tmp_path)
    assert cards[0]["aligned_to_hour"] is True
    assert cards[1]["aligned_to_hour"] is False
    # Alignment must not cost samples.
    assert len(read_all(tmp_path)) == int(RATE * 6)


def test_a_sliver_is_rolled_into_a_full_segment(tmp_path):
    """Start at 18:37:05.5 — 2225.5 s into the hour, 0.5 s short of a 2 s
    boundary. Less than a second is not worth its own file."""
    clock = FakeClock(datetime(2026, 11, 10, 18, 37, 5, 500000, tzinfo=TZ))
    writer = make_writer(tmp_path, clock, align_to_hour=True)
    feed_in_blocks(writer, ramp(SEG_FRAMES), [SEG_FRAMES], clock)
    writer.close()
    assert sf.info(sorted(tmp_path.glob("*.wav"))[0]).frames == SEG_FRAMES
    assert sidecars(tmp_path)[0]["aligned_to_hour"] is False


def test_dropouts_are_recorded_with_in_segment_offsets(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(1000))
    writer.write(np.zeros(500, dtype=np.int16), dropout_reason="input_overflow")
    writer.write(ramp(1000))
    writer.close()
    assert sidecars(tmp_path)[0]["dropouts"] == [
        {"offset_frames": 1000, "frames": 500, "reason": "input_overflow"}
    ]


def test_a_dropout_spanning_a_boundary_is_recorded_in_both_segments(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(SEG_FRAMES - 100))
    writer.write(np.zeros(300, dtype=np.int16), dropout_reason="reconnect")
    writer.close()
    first, second = sidecars(tmp_path)
    assert first["dropouts"] == [{"offset_frames": SEG_FRAMES - 100, "frames": 100, "reason": "reconnect"}]
    assert second["dropouts"] == [{"offset_frames": 0, "frames": 200, "reason": "reconnect"}]


def test_unmeasured_loss_is_recorded_with_zero_frames(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(10))
    writer.note_dropout("input_overflow_unmeasured", 0)
    writer.close()
    assert sidecars(tmp_path)[0]["dropouts"] == [
        {"offset_frames": 10, "frames": 0, "reason": "input_overflow_unmeasured"}
    ]


def test_session_and_contiguity_flags(tmp_path, clock):
    writer = make_writer(tmp_path, clock, session_id="sess-1")
    feed_in_blocks(writer, ramp(SEG_FRAMES * 3), [SEG_FRAMES], clock)
    writer.close()
    cards = sidecars(tmp_path)
    assert [c["contiguous_with_previous"] for c in cards] == [False, True, True]
    assert {c["session_id"] for c in cards} == {"sess-1"}
    assert [c["segment_index"] for c in cards] == [0, 1, 2]
    assert [c["frame_offset_in_session"] for c in cards] == [0, SEG_FRAMES, 2 * SEG_FRAMES]


def test_break_continuity_marks_the_next_segment(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(1000))
    writer.break_continuity()
    clock.advance(600)  # an outage too long to pad
    writer.write(ramp(1000))
    writer.close()
    cards = sidecars(tmp_path)
    assert [c["complete"] for c in cards] == [False, False]
    assert [c["contiguous_with_previous"] for c in cards] == [False, False]


def test_ledger_restarts_after_a_continuity_break(tmp_path, clock):
    """Across a break the frame ledger means nothing, so its origin resets to
    the new segment's wall-clock start."""
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(RATE))
    writer.break_continuity()
    clock.advance(3600)
    writer.write(ramp(RATE))
    writer.close()
    cards = sidecars(tmp_path)
    assert cards[1]["start_from_frame_ledger"].startswith("2026-11-10T19:37:")


def test_sidecar_carries_both_clocks_and_capture_provenance(tmp_path, clock):
    writer = make_writer(
        tmp_path, clock,
        capture_info={"capture_device": "USB PnP (hw:1,0)", "capture_rate": 48000,
                      "capture_channels": 2, "resampled": True},
        stats_provider=lambda: {"measured_input_rate_hz": 47997.6, "drift_ppm": -50.0},
    )
    writer.write(ramp(SEG_FRAMES))
    writer.close()
    card = sidecars(tmp_path)[0]
    assert card["start_local"].startswith("2026-11-10T18:37:05")
    assert card["start_utc"].startswith("2026-11-10T23:37:05")
    assert card["start_from_frame_ledger"].startswith("2026-11-10T18:37:05")
    assert card["capture_rate"] == 48000 and card["resampled"] is True
    assert card["drift_ppm"] == -50.0
    assert (card["sample_rate"], card["channels"], card["subtype"]) == (RATE, 1, "PCM_16")
    assert card["frames"] == SEG_FRAMES and card["duration_s"] == SEG
    assert card["complete"] is True and card["repaired"] is False


def test_channel_events_attach_to_the_segment_being_written(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.note_channel_event({"observed_utc": "t0", "channel_name": "KTLA"})  # before any file
    writer.write(ramp(1000))
    writer.note_channel_event({"observed_utc": "t1", "channel_name": "ESPN"})
    writer.write(ramp(SEG_FRAMES))  # rotates
    writer.close()
    first, second = sidecars(tmp_path)
    assert [e["channel_name"] for e in first["channel_events"]] == ["KTLA", "ESPN"]
    assert [e["offset_frames"] for e in first["channel_events"]] == [0, 1000]
    assert second["channel_events"] == []


def test_no_part_files_survive_and_sidecar_precedes_the_rename(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(SEG_FRAMES))
    writer.close()
    assert list(tmp_path.glob("*.part")) == []
    for wav in tmp_path.glob("*.wav"):
        assert wav.with_suffix(".json").exists()


def test_interrupted_segment_is_finalized_as_incomplete(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(ramp(1234))
    writer.close()  # as SIGTERM would
    card = sidecars(tmp_path)[0]
    assert card["complete"] is False and card["frames"] == 1234
    assert sf.info(sorted(tmp_path.glob("*.wav"))[0]).frames == 1234


def test_name_collisions_get_a_suffix(tmp_path, clock):
    writer = make_writer(tmp_path, clock)  # clock never advances
    feed_in_blocks(writer, ramp(SEG_FRAMES * 2), [SEG_FRAMES])
    writer.close()
    assert [p.stem for p in sorted(tmp_path.glob("*.wav"))] == [
        "2026-11-10_18-37-05", "2026-11-10_18-37-05_1",
    ]


def test_disk_guard_refuses_to_open_a_segment(tmp_path, clock):
    writer = make_writer(tmp_path, clock, min_free_bytes=1 << 62)
    with pytest.raises(DiskSpaceExhausted, match="free"):
        writer.write(ramp(100))


def test_empty_write_is_a_noop(tmp_path, clock):
    writer = make_writer(tmp_path, clock)
    writer.write(np.empty(0, dtype=np.int16))
    writer.close()
    assert list(tmp_path.glob("*.wav")) == []


def test_sidecar_exists_before_the_segment_is_finished(tmp_path, clock):
    """Written at open and refreshed as we go, so a hard kill still leaves start
    time, session, and provenance on disk for wavrepair to build on."""
    writer = make_writer(tmp_path, clock, session_id="sess-9",
                         capture_info={"capture_device": "dev", "capture_rate": 48000})
    writer.write(ramp(1000))

    card = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert card["session_id"] == "sess-9"
    assert card["start_local"].startswith("2026-11-10T18:37:05")
    assert card["capture_device"] == "dev"
    assert card["complete"] is False
    assert list(tmp_path.glob("*.wav.part"))  # audio still being written
    writer.close()


def test_in_progress_sidecar_is_refreshed_with_dropouts(tmp_path, clock):
    writer = make_writer(tmp_path, clock, flush_seconds=0.01)
    writer.write(ramp(100))
    writer.write(np.zeros(50, dtype=np.int16), dropout_reason="reconnect")
    writer.write(ramp(2000))  # crosses the flush threshold, rewriting the sidecar
    card = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert card["dropouts"] == [{"offset_frames": 100, "frames": 50, "reason": "reconnect"}]
    writer.close()
