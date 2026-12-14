"""Padded silence must never reach training. The highest-value test here.

A dropout is fabricated silence, and a silence dip is the strongest boundary
cue a commercial detector has. An unmasked pad is therefore a *fake* ad
boundary that the model will learn eagerly -- and nothing crashes, the features
just quietly get worse. So this asserts the mask covers what the recorder said
it fabricated, in both segments when a pad straddles a boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeClock
from sorinity.audio.segmenter import SegmentWriter
from sorinity.dataset.index import load_segments, usable_mask

RATE = 32000
SEG_FRAMES = RATE * 4          # 4 s segments keep the test fast
STEP_FRAMES = RATE // 2        # the 0.5 s feature grid


def ramp(n: int) -> np.ndarray:
    """Distinct-valued int16, so a lost or duplicated sample is detectable."""
    return (np.arange(n) % 20000 - 10000).astype(np.int16)


def _writer(tmp_path, clock):
    return SegmentWriter(
        tmp_path, segment_frames=SEG_FRAMES, sample_rate=RATE, align_to_hour=False, clock=clock
    )


def test_measured_pad_is_masked_with_a_guard(tmp_path):
    clock = FakeClock()
    writer = _writer(tmp_path, clock)
    writer.write(ramp(RATE))                                        # 1 s clean
    writer.write(np.zeros(RATE // 2, np.int16), dropout_reason="input_overflow")
    writer.write(ramp(RATE))
    writer.close()

    seg = load_segments(tmp_path, require_complete=False)[0]
    assert [d.reason for d in seg.dropouts] == ["input_overflow"]
    assert seg.fabricated_frames == RATE // 2

    mask = usable_mask(seg, step_frames=STEP_FRAMES, guard_s=1.0)
    pad_steps = slice(RATE // STEP_FRAMES, (RATE + RATE // 2) // STEP_FRAMES)
    assert not mask[pad_steps].any(), "the padded steps themselves must be masked"
    # The guard reaches a second either side: the pad's edges are fabricated
    # transients, which is the part a boundary detector would latch onto.
    assert not mask[0], "guard should reach back over the second before the pad"


def test_unknown_extent_dropout_masks_a_wide_neighbourhood(tmp_path):
    """``frames: 0`` means loss happened but nobody could measure how much."""
    clock = FakeClock()
    writer = _writer(tmp_path, clock)
    writer.write(ramp(RATE * 2))
    # `note_dropout` is the API for a loss with no measurable extent: `write`
    # returns early on empty input, so there is nothing to attach a reason to.
    writer.note_dropout("input_overflow_unmeasured", frames=0)
    writer.write(ramp(RATE))
    writer.close()

    seg = load_segments(tmp_path, require_complete=False)[0]
    unmeasured = [d for d in seg.dropouts if not d.measured]
    assert unmeasured, "an unmeasured loss must still be recorded"
    assert seg.fabricated_frames == 0, "nothing should have been padded"

    narrow = usable_mask(seg, step_frames=STEP_FRAMES, unknown_guard_s=0.5)
    wide = usable_mask(seg, step_frames=STEP_FRAMES, unknown_guard_s=1.5)
    assert (~wide).sum() > (~narrow).sum(), "unknown extent must widen the mask"


def test_pad_straddling_a_segment_boundary_is_masked_in_both(tmp_path):
    """The writer records a straddling pad once per segment it touches."""
    clock = FakeClock()
    writer = _writer(tmp_path, clock)
    writer.write(ramp(SEG_FRAMES - RATE // 4))
    # Half a second of pad, landing across the rotation point.
    writer.write(np.zeros(RATE // 2, np.int16), dropout_reason="queue_overrun")
    writer.write(ramp(SEG_FRAMES))
    writer.close()

    segments = load_segments(tmp_path, require_complete=False)
    assert len(segments) >= 2
    touched = [s for s in segments if s.dropouts]
    assert len(touched) >= 2, "both segments should carry the straddling pad"
    for seg in touched:
        mask = usable_mask(seg, step_frames=STEP_FRAMES)
        assert not mask.all(), f"{seg.wav.name} has a pad but a fully-open mask"


def test_run_start_is_guarded(tmp_path):
    """A non-contiguous segment's opening steps sit on a broken timeline."""
    clock = FakeClock()
    writer = _writer(tmp_path, clock)
    writer.write(ramp(RATE * 2))
    writer.close()

    seg = load_segments(tmp_path, require_complete=False)[0]
    assert not seg.contiguous_with_previous
    mask = usable_mask(seg, step_frames=STEP_FRAMES, guard_s=1.0)
    assert not mask[0] and not mask[1], "the first second of a run must be masked"
    assert mask[-1], "and the rest must survive"


def test_clean_segment_is_entirely_usable(tmp_path):
    clock = FakeClock()
    writer = _writer(tmp_path, clock)
    writer.write(ramp(SEG_FRAMES))
    writer.write(ramp(SEG_FRAMES))
    writer.close()

    segments = load_segments(tmp_path, require_complete=False)
    contiguous = [s for s in segments if s.contiguous_with_previous]
    assert contiguous, "the second segment should be contiguous"
    assert usable_mask(contiguous[0], step_frames=STEP_FRAMES).all()
