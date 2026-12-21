"""The two-clocks rules, driven through the real callback.

These exercise ``ContinuousCapture._callback`` directly with synthetic PortAudio
arguments, so they test the actual accounting code rather than a stand-in.
"""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.audio.capture import PAD, ContinuousCapture, LossEvent

RATE = 48000
BLOCK = 4096


class Status:
    """Stands in for PortAudio's CallbackFlags."""

    def __init__(self, input_overflow: bool = False) -> None:
        self.input_overflow = input_overflow


class TimeInfo:
    def __init__(self, adc: float) -> None:
        self.inputBufferAdcTime = adc


@pytest.fixture
def capture() -> ContinuousCapture:
    return ContinuousCapture(0, RATE, 1, blocksize=BLOCK, queue_blocks=1_000_000)


def feed(capture, *, blocks: int, ppm: float = 0.0, adc_start: float = 10.0, overflow_at=()):
    """Drive the callback as a device whose crystal is off by ``ppm`` would."""
    adc = adc_start
    # A slow crystal delivers each block's worth of samples over slightly MORE
    # than nominal time, so its own ADC clock advances by more per block.
    per_block = (BLOCK / RATE) * (1 + ppm / 1e6)
    data = np.zeros((BLOCK, 1), dtype=np.int16)
    for i in range(blocks):
        capture._callback(data, BLOCK, TimeInfo(adc), Status(i in overflow_at))
        adc += per_block
    return adc


def test_clock_drift_alone_never_pads(capture):
    """The regression test for the original design.

    A device 200 ppm slow drifts ~0.72 s away from the wall clock over an hour.
    Comparing frames against time.monotonic() would "correct" that by injecting
    fabricated silence forever. Padding must only ever follow a reported loss.
    """
    feed(capture, blocks=int(3600 * RATE / BLOCK), ppm=-200.0)
    assert capture.losses == []
    assert capture.frames_padded == 0


def test_fast_clock_drift_also_never_pads(capture):
    feed(capture, blocks=int(3600 * RATE / BLOCK), ppm=+200.0)
    assert capture.losses == []
    assert capture.frames_padded == 0


def test_overflow_gap_is_measured_on_the_device_clock():
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK, queue_blocks=1_000_000)
    data = np.zeros((BLOCK, 1), dtype=np.int16)
    adc = 10.0
    capture._callback(data, BLOCK, TimeInfo(adc), Status(False))

    lost = 500  # frames the device dropped on the floor
    adc += BLOCK / RATE + lost / RATE
    capture._callback(data, BLOCK, TimeInfo(adc), Status(True))

    # The loss rides along with the next block, so look at what was queued.
    queued = [capture._queue.get_nowait() for _ in range(capture._queue.qsize())]
    losses = [e for _, evs in queued for e in evs]
    assert len(losses) == 1
    assert losses[0].reason == "input_overflow"
    assert losses[0].frames == lost


def test_drift_cannot_inflate_a_real_overflow_measurement():
    """Even on a 200 ppm device, a spurious overflow flag yields ~nothing."""
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK, queue_blocks=1_000_000)
    feed(capture, blocks=20, ppm=+200.0, overflow_at={10})
    queued = [capture._queue.get_nowait() for _ in range(capture._queue.qsize())]
    losses = [e for _, evs in queued for e in evs]
    assert len(losses) == 1
    # 4096 frames * 200 ppm is well under one frame of error.
    assert losses[0].frames <= 2


def test_unusable_adc_timestamps_pad_nothing_but_still_report():
    """Some backends report no ADC time. Guessing a length would fabricate
    audio, so we pad nothing — but the loss must still reach the sidecar."""
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK, queue_blocks=1_000_000)
    data = np.zeros((BLOCK, 1), dtype=np.int16)
    capture._callback(data, BLOCK, TimeInfo(0.0), Status(False))
    capture._callback(data, BLOCK, TimeInfo(0.0), Status(True))

    queued = [capture._queue.get_nowait() for _ in range(capture._queue.qsize())]
    emitted = []
    for payload, losses in queued:
        emitted.extend(capture._emit(payload, losses))

    assert capture.frames_padded == 0
    markers = [b for b in emitted if b.kind == PAD]
    assert len(markers) == 1
    assert markers[0].samples.size == 0
    assert markers[0].reason == "input_overflow_unmeasured"


def test_queue_overrun_is_accounted_in_stream_order():
    """When our consumer falls behind we keep the older audio and record what
    we threw away, attached to the next block that fit — i.e. in stream order."""
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK, queue_blocks=2)
    data = np.arange(BLOCK, dtype=np.int16).reshape(BLOCK, 1)
    for i in range(4):  # two fit, two are dropped
        capture._callback(data, BLOCK, TimeInfo(10.0 + i * BLOCK / RATE), Status(False))

    assert capture.queue_drops == 2
    assert capture._queue.qsize() == 2
    # Nothing was attached to the two that fit...
    first, second = capture._queue.get_nowait(), capture._queue.get_nowait()
    assert first[1] == [] and second[1] == []
    # ...the losses wait for the next block that gets through.
    capture._callback(data, BLOCK, TimeInfo(99.0), Status(False))
    _, losses = capture._queue.get_nowait()
    assert [(e.frames, e.reason) for e in losses] == [
        (BLOCK, "queue_overrun"),
        (BLOCK, "queue_overrun"),
    ]


def test_measured_rate_reports_drift_without_correcting_it():
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK)
    capture._stream_started = 0.0
    capture._last_callback = 10.0
    capture.frames_captured = int(RATE * 10 * (1 - 150 / 1e6))
    assert capture.drift_ppm == pytest.approx(-150, abs=1)
    assert capture.losses == []  # reported, never corrected for


def test_losses_do_not_masquerade_as_clock_drift():
    """Lost frames are added back when measuring the rate.

    Without this, a stream that lost a quarter of its frames reported
    -250000 ppm "drift" — a number that says nothing about the crystal. Loss and
    drift are separate facts and the sidecar reports them separately.
    """
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK)
    capture._stream_started = 0.0
    capture._last_callback = 10.0
    # Ten seconds of a perfect 48 kHz device, a quarter of it lost in transit.
    delivered = RATE * 10
    capture.frames_captured = int(delivered * 0.75)
    capture.frames_lost_in_stream = delivered - capture.frames_captured

    assert capture.drift_ppm == pytest.approx(0, abs=1)
    assert capture.loss_ratio == pytest.approx(0.25, abs=0.001)


def test_reconnect_pads_are_excluded_from_the_rate(capture):
    """The device produced nothing during an outage, so those padded frames must
    not be counted as frames it delivered."""
    events = [LossEvent(RATE * 5, "reconnect")]
    list(capture._emit(np.zeros((BLOCK, 1), dtype=np.int16), events))
    assert capture.frames_padded == RATE * 5
    assert capture.frames_lost_in_stream == 0


def test_pathological_loss_is_logged_as_an_error(caplog):
    capture = ContinuousCapture(0, RATE, 1, blocksize=BLOCK, health_check_blocks=1)
    data = np.zeros((BLOCK, 1), dtype=np.int16)
    with caplog.at_level("ERROR"):
        list(capture._emit(data, [LossEvent(BLOCK * 20, "input_overflow")]))
    assert "fabricated silence" in caplog.text
