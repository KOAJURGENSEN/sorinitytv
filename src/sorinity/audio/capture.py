"""Continuous capture from one long-lived input stream.

The stream is opened once and never reopened per segment: closing and reopening a
device costs tens to hundreds of milliseconds, which is exactly how gaps get into
a recording that is supposed to be gapless.

**The device sample clock is the source of truth for sample math.** A USB capture
device's crystal is off nominal by tens to hundreds of ppm, so comparing frames
captured against ``time.monotonic()`` and "correcting" the difference would inject
fabricated silence into every slow device forever and never fire on a fast one.
At 100 ppm that error is ~0.36 s per hour. So we pad only for *known* gaps:

* ``input_overflow`` — PortAudio tells us samples were lost, and the gap between
  consecutive callbacks' ``inputBufferAdcTime`` (which *is* the device clock)
  tells us how many.
* ``queue_overrun`` — our own consumer fell behind, so we know exactly how many
  frames we threw away.
* ``reconnect`` — the device vanished. There is no device clock while it is gone,
  so the outage is necessarily measured on the wall clock. This is the one
  legitimate use of the wall clock in sample math.

Every pad is reported as a ``LossEvent`` so it lands in the segment sidecar and
training can mask it. Fabricated silence is a *fake* commercial-boundary cue.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Protocol

import numpy as np

from .devices import _sd

log = logging.getLogger(__name__)

AUDIO = "audio"
PAD = "pad"
DISCONTINUITY = "discontinuity"

#: An outage longer than this is not padded with silence — hours of fabricated
#: silence is worse than an honest break in the timeline.
DEFAULT_MAX_PAD_SECONDS = 60.0


@dataclass
class CaptureBlock:
    """One block of mono int16 audio, or a marker.

    ``PAD`` blocks are emitted separately from ``AUDIO`` blocks rather than being
    spliced into them, so the writer can record a padded region's exact extent in
    output frames after resampling.
    """

    samples: np.ndarray
    kind: str = AUDIO
    reason: str | None = None


@dataclass
class LossEvent:
    """``frames=None`` means the loss was real but unmeasurable, so nothing was
    padded; ``frames=0`` means the overflow flag fired but no gap was measurable."""

    frames: int | None
    reason: str


def downmix_to_mono(data: np.ndarray, channels: int) -> np.ndarray:
    """Average the channels. Sums in int32 so a hot stereo pair cannot overflow."""
    if data.ndim == 1:
        return data
    if data.shape[1] == 1:
        return data[:, 0]
    return (data.astype(np.int32).sum(axis=1) // data.shape[1]).astype(np.int16)


class CaptureSource(Protocol):
    """What the recorder needs from a capture source, so tests can substitute one."""

    samplerate: int

    def start(self) -> None: ...
    def blocks(self) -> Iterator[CaptureBlock]: ...
    def stop(self) -> None: ...
    @property
    def losses(self) -> list[LossEvent]: ...
    @property
    def measured_rate_hz(self) -> float | None: ...
    @property
    def drift_ppm(self) -> float | None: ...
    @property
    def loss_ratio(self) -> float: ...


class ContinuousCapture:
    def __init__(
        self,
        device_index: int,
        samplerate: int,
        channels: int = 1,
        *,
        blocksize: int = 0,
        queue_blocks: int = 512,
        stall_timeout: float = 2.0,
        max_backoff: float = 30.0,
        max_pad_seconds: float = DEFAULT_MAX_PAD_SECONDS,
        device_name: str = "",
        loss_alarm_ratio: float = 0.01,
        health_check_blocks: int = 500,
    ) -> None:
        self.device_index = device_index
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self.stall_timeout = stall_timeout
        self.max_backoff = max_backoff
        self.max_pad_seconds = max_pad_seconds
        self.device_name = device_name or str(device_index)
        self.loss_alarm_ratio = loss_alarm_ratio
        self.health_check_blocks = health_check_blocks
        self._health_countdown = health_check_blocks

        self._queue: queue.Queue = queue.Queue(maxsize=queue_blocks)
        self._stop = threading.Event()
        self._stream = None

        # Callback-owned state. Only the audio callback touches these.
        self._pending: list[LossEvent] = []
        self._prev_adc: float | None = None
        self._prev_frames = 0
        self._last_callback = 0.0

        self._losses: list[LossEvent] = []
        self.frames_captured = 0
        self.frames_padded = 0
        # Frames the device delivered but we never got, while the stream was
        # running. Counted back into the rate measurement below.
        self.frames_lost_in_stream = 0
        self.queue_drops = 0
        self.reconnects = 0
        self._active_seconds = 0.0
        self._stream_started: float | None = None

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._open_stream()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._stop.set()
        self._close_stream()

    def _open_stream(self) -> None:
        sd = _sd()
        # latency="high" buys the largest device buffer the backend will give us.
        # This is a recorder; throughput and xrun-resistance beat latency.
        self._stream = sd.InputStream(
            device=self.device_index,
            channels=self.channels,
            samplerate=self.samplerate,
            dtype="int16",
            blocksize=self.blocksize,
            latency="high",
            callback=self._callback,
        )
        # The ADC time base restarts with the stream, so forget the old one.
        self._prev_adc = None
        self._prev_frames = 0
        self._last_callback = time.monotonic()
        self._stream_started = self._last_callback
        self._stream.start()
        log.info(
            "capture open: %s %dch @ %d Hz, blocksize %d",
            self.device_name, self.channels, self.samplerate, self.blocksize,
        )

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        if self._stream_started is not None:
            self._active_seconds += max(0.0, self._last_callback - self._stream_started)
            self._stream_started = None
        try:
            stream.abort()
            stream.close()
        except Exception as exc:  # pragma: no cover - device already gone
            log.debug("ignoring error closing stream: %s", exc)

    # ----------------------------------------------------------------- callback

    def _callback(self, indata, frames, time_info, status) -> None:
        """Runs on PortAudio's thread. No file I/O, no logging, no allocation
        beyond the one buffer copy."""
        self._last_callback = time.monotonic()
        adc = float(getattr(time_info, "inputBufferAdcTime", 0.0) or 0.0)

        if status and status.input_overflow:
            self._pending.append(
                LossEvent(self._lost_frames_from_adc(adc, frames), "input_overflow")
            )

        self._prev_adc = adc
        self._prev_frames = frames

        try:
            self._queue.put_nowait((indata.copy(), self._pending))
            self._pending = []
        except queue.Full:
            # Consumer is behind. Keep the older audio — continuity matters more
            # than recency — and account for this block as lost. Attaching the
            # loss to the next block that fits keeps it in stream order.
            self._pending.append(LossEvent(frames, "queue_overrun"))
            self.queue_drops += 1

    def _lost_frames_from_adc(self, adc: float, frames: int) -> int | None:
        """How many frames the overflow ate, measured on the device clock.

        Returns ``None`` when the backend gives us no usable ADC timestamps, in
        which case we pad nothing rather than guess.
        """
        if self._prev_adc is None or adc <= 0.0 or self._prev_adc <= 0.0:
            return None
        gap = adc - self._prev_adc - self._prev_frames / self.samplerate
        return max(0, int(round(gap * self.samplerate)))

    # ----------------------------------------------------------------- consumer

    def blocks(self) -> Iterator[CaptureBlock]:
        while not self._stop.is_set():
            try:
                data, losses = self._queue.get(timeout=0.25)
            except queue.Empty:
                if self._stop.is_set():
                    break
                if not self._healthy():
                    yield from self._reconnect()
                continue
            yield from self._emit(data, losses)
        # Drain what the callback already handed us so the tail is not truncated.
        while True:
            try:
                data, losses = self._queue.get_nowait()
            except queue.Empty:
                break
            yield from self._emit(data, losses)
        self._close_stream()

    def _emit(self, data: np.ndarray, losses: list[LossEvent]) -> Iterator[CaptureBlock]:
        for event in losses:
            self._losses.append(event)
            if event.frames:
                self.frames_padded += event.frames
                if event.reason != "reconnect":
                    self.frames_lost_in_stream += event.frames
                log.warning("%s: padding %d frames (%s)", self.device_name, event.frames, event.reason)
                yield CaptureBlock(self._silence(event.frames), kind=PAD, reason=event.reason)
            else:
                # Nothing to pad, but a loss we cannot size is still a loss at a
                # known position: emit a zero-length marker so it reaches the
                # sidecar instead of living only in the log.
                log.warning(
                    "%s: %s with %s gap — recording the event, padding nothing",
                    self.device_name, event.reason,
                    "no measurable" if event.frames == 0 else "an unmeasurable",
                )
                yield CaptureBlock(
                    self._silence(0), kind=PAD, reason=f"{event.reason}_unmeasured"
                )
        mono = downmix_to_mono(data, self.channels)
        self.frames_captured += len(mono)
        self._check_loss_health()
        yield CaptureBlock(mono, kind=AUDIO)

    def _check_loss_health(self) -> None:
        """Shout if we are fabricating a meaningful share of the recording.

        A blocksize at the device's max ALSA period size overflows on nearly
        every callback, which otherwise looks like a working recorder quietly
        writing mostly silence.
        """
        self._health_countdown -= 1
        if self._health_countdown > 0:
            return
        self._health_countdown = self.health_check_blocks
        ratio = self.loss_ratio
        if ratio > self.loss_alarm_ratio:
            log.error(
                "%s: %.1f%% of this stream is fabricated silence (%d of %d frames lost). "
                "The capture settings are wrong for this device — try --blocksize 0.",
                self.device_name, ratio * 100, self.frames_lost_in_stream,
                self.frames_captured + self.frames_lost_in_stream,
            )

    def _healthy(self) -> bool:
        if self._stream is None:
            return False
        try:
            if not self._stream.active:
                return False
        except Exception:  # pragma: no cover - device yanked mid-query
            return False
        return (time.monotonic() - self._last_callback) < self.stall_timeout

    def _reconnect(self) -> Iterator[CaptureBlock]:
        started = time.monotonic()
        log.warning("%s: stream stalled or stopped; reconnecting", self.device_name)
        self._close_stream()
        backoff = 1.0
        attempt = 0
        while not self._stop.is_set():
            attempt += 1
            try:
                self._open_stream()
            except Exception as exc:
                log.warning(
                    "%s: reopen attempt %d failed (%s); retrying in %.0fs",
                    self.device_name, attempt, exc, backoff,
                )
                if self._stop.wait(backoff):
                    return
                backoff = min(backoff * 2, self.max_backoff)
                continue

            self.reconnects += 1
            outage = time.monotonic() - started
            if outage > self.max_pad_seconds:
                # Padding hours of silence would be worse than an honest break.
                log.error(
                    "%s: back after %.0fs — too long to pad, breaking the timeline instead",
                    self.device_name, outage,
                )
                self._losses.append(LossEvent(None, "reconnect_timeline_break"))
                yield CaptureBlock(self._silence(0), kind=DISCONTINUITY, reason="reconnect")
                return

            pad = int(round(outage * self.samplerate))
            log.warning("%s: back after %.2fs outage; padding %d frames", self.device_name, outage, pad)
            self._losses.append(LossEvent(pad, "reconnect"))
            if pad > 0:
                self.frames_padded += pad
                yield CaptureBlock(self._silence(pad), kind=PAD, reason="reconnect")
            return

    @staticmethod
    def _silence(frames: int) -> np.ndarray:
        return np.zeros(int(frames), dtype=np.int16)

    # -------------------------------------------------------------------- stats

    @property
    def losses(self) -> list[LossEvent]:
        return self._losses

    @property
    def active_seconds(self) -> float:
        seconds = self._active_seconds
        if self._stream_started is not None:
            seconds += max(0.0, self._last_callback - self._stream_started)
        return seconds

    @property
    def measured_rate_hz(self) -> float | None:
        """The device's actual sample rate. Reported, never corrected for.

        Lost frames are added back: the device produced them, we just never
        received them. Without that, a lossy stretch reads as impossible crystal
        drift (a 25% loss burst looked like -250000 ppm) and the number stops
        meaning anything about the clock.
        """
        seconds = self.active_seconds
        if seconds < 1.0 or not self.frames_captured:
            return None
        return (self.frames_captured + self.frames_lost_in_stream) / seconds

    @property
    def loss_ratio(self) -> float:
        """Fraction of the stream that was lost and padded with silence."""
        total = self.frames_captured + self.frames_lost_in_stream
        return self.frames_lost_in_stream / total if total else 0.0

    @property
    def drift_ppm(self) -> float | None:
        measured = self.measured_rate_hz
        if measured is None:
            return None
        return (measured / self.samplerate - 1.0) * 1e6


@dataclass
class SyntheticCapture:
    """A capture source backed by generated audio, for tests and dry runs.

    ``script`` injects markers at given block indices, e.g.
    ``{3: CaptureBlock(np.zeros(800, np.int16), PAD, "input_overflow")}``.
    """

    #: 0 means "let the backend choose", exactly as it does for a real stream.
    #: Treating it literally would mean zero-frame blocks and an endless loop.
    DEFAULT_SYNTHETIC_BLOCK = 1024

    samplerate: int = 32000
    total_frames: int = 32000
    blocksize: int = 0
    freq: float = 440.0
    script: dict[int, CaptureBlock] = field(default_factory=dict)
    _losses: list[LossEvent] = field(default_factory=list, init=False)

    def start(self) -> None:
        self._phase = 0
        self._block = self.blocksize if self.blocksize > 0 else self.DEFAULT_SYNTHETIC_BLOCK

    def stop(self) -> None:
        self.total_frames = min(self.total_frames, getattr(self, "_phase", 0))

    def close(self) -> None:
        self.stop()

    def blocks(self) -> Iterator[CaptureBlock]:
        index = 0
        while self._phase < self.total_frames:
            marker = self.script.get(index)
            if marker is not None:
                if marker.kind == PAD:
                    self._losses.append(LossEvent(len(marker.samples), marker.reason or PAD))
                yield marker
            n = min(self._block, self.total_frames - self._phase)
            t = (np.arange(self._phase, self._phase + n) / self.samplerate).astype(np.float64)
            block = (np.sin(2 * np.pi * self.freq * t) * 12000).astype(np.int16)
            self._phase += n
            index += 1
            yield CaptureBlock(block, kind=AUDIO)

    @property
    def losses(self) -> list[LossEvent]:
        return self._losses

    @property
    def measured_rate_hz(self) -> float | None:
        return float(self.samplerate)

    @property
    def drift_ppm(self) -> float | None:
        return 0.0

    @property
    def loss_ratio(self) -> float:
        return 0.0
