"""Sample-exact segmentation of a continuous stream into hourly files.

Two clocks, two jobs:

* The **frame ledger** (device clock) decides *where* segment boundaries fall, so
  every completed segment holds exactly one hour of samples and consecutive
  segments abut with no lost samples. A block that straddles a boundary is split,
  never rounded, delayed, or dropped.
* The **wall clock** (NTP) names the files. Deriving names from the frame ledger
  instead would tie them to the device crystal and drift ~8.6 s/day at 100 ppm
  away from the broadcast schedules the names exist to match. The sidecar carries
  both views, so sample math stays exact while names stay honest.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .. import __version__
from ..config import SAMPLE_RATE, SEGMENT_FRAMES

log = logging.getLogger(__name__)

SIDECAR_SCHEMA = 1
PART_SUFFIX = ".part"


class DiskSpaceExhausted(RuntimeError):
    pass


def new_session_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def local_now() -> datetime:
    return datetime.now().astimezone()


class SegmentWriter:
    def __init__(
        self,
        output_dir: Path | str,
        *,
        sample_rate: int = SAMPLE_RATE,
        segment_frames: int = SEGMENT_FRAMES,
        align_to_hour: bool = True,
        min_free_bytes: int = 0,
        session_id: str | None = None,
        capture_info: dict[str, Any] | None = None,
        stats_provider: Callable[[], dict[str, Any]] | None = None,
        clock: Callable[[], datetime] = local_now,
        flush_seconds: float = 10.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.segment_frames = int(segment_frames)
        self.align_to_hour = align_to_hour
        self.min_free_bytes = int(min_free_bytes)
        self.session_id = session_id or new_session_id()
        self.capture_info = dict(capture_info or {})
        self.stats_provider = stats_provider
        self._clock = clock
        self._flush_every = max(1, int(flush_seconds * self.sample_rate))

        self._file: sf.SoundFile | None = None
        self._part_path: Path | None = None
        self._final_path: Path | None = None
        self._frames_in_current = 0
        self._target_frames = self.segment_frames
        self._frames_since_flush = 0
        self._segment_index = 0
        self._contiguous_next = False
        self._aligned_current = False
        self._start_local: datetime | None = None
        self._segment_start_frames = 0

        self._dropouts: list[dict[str, Any]] = []
        self._channel_events: list[dict[str, Any]] = []
        self._pending_events: list[dict[str, Any]] = []
        self._pending_dropouts: list[tuple[str, int]] = []

        self._total_frames = 0
        # Origin of the current contiguous timeline, reset by break_continuity().
        self._ledger_origin_time: datetime | None = None
        self._ledger_origin_frames = 0

        self.segments_written: list[Path] = []

    # ------------------------------------------------------------------ writing

    @property
    def total_frames(self) -> int:
        """Output frames written in this session, across all segments."""
        return self._total_frames

    @property
    def segment_seconds(self) -> float:
        return self.segment_frames / self.sample_rate

    def write(self, samples: np.ndarray, *, dropout_reason: str | None = None) -> None:
        """Append mono int16 samples, rotating files on exact frame boundaries.

        ``dropout_reason`` marks these samples as fabricated (padded silence) so
        the sidecar records their extent and training can mask them.
        """
        if samples.size == 0:
            return
        position = 0
        total = len(samples)
        while position < total:
            if self._file is None:
                self._open_segment()
            room = self._target_frames - self._frames_in_current
            take = int(min(room, total - position))
            chunk = samples[position : position + take]

            if dropout_reason:
                # A pad straddling a boundary is recorded once per segment it
                # touches, each with an offset local to that segment.
                self._dropouts.append(
                    {
                        "offset_frames": self._frames_in_current,
                        "frames": take,
                        "reason": dropout_reason,
                    }
                )

            self._file.write(chunk)
            self._frames_in_current += take
            self._total_frames += take
            self._frames_since_flush += take
            position += take

            if self._frames_since_flush >= self._flush_every:
                self._file.flush()
                self._frames_since_flush = 0
                # Keep dropouts and channel events on disk too, so a crash
                # loses at most one flush interval of metadata.
                self._write_sidecar(frames=self._frames_in_current, complete=False)

            if self._frames_in_current >= self._target_frames:
                self._finalize(complete=True)

    def note_dropout(self, reason: str, frames: int = 0) -> None:
        """Record a loss at the current position without writing samples.

        Used for losses whose extent could not be measured: ``frames: 0`` with a
        ``_unmeasured`` reason means "audio was lost here, extent unknown".
        """
        if self._file is None:
            self._pending_dropouts.append((reason, frames))
            return
        self._dropouts.append(
            {"offset_frames": self._frames_in_current, "frames": frames, "reason": reason}
        )

    def note_channel_event(self, event: dict[str, Any]) -> None:
        """Attach a channel/app observation to the segment being written."""
        if self._file is None:
            self._pending_events.append(event)
            return
        self._channel_events.append(
            {
                **event,
                "offset_frames": self._frames_in_current,
                "frame_offset_in_session": self._total_frames,
            }
        )

    def break_continuity(self) -> None:
        """End the current timeline: the next segment is not sample-contiguous
        with the previous one. Used when an outage was too long to pad."""
        if self._file is not None:
            self._finalize(complete=False)
        self._contiguous_next = False
        self._ledger_origin_time = None
        log.warning("timeline continuity broken; next segment starts a new timeline")

    def close(self) -> None:
        if self._file is not None:
            self._finalize(complete=False)

    # ------------------------------------------------------------- segment files

    def _open_segment(self) -> None:
        self._guard_disk()
        now = self._clock()
        self._target_frames, self._aligned_current = self._target_for(now)

        base = now.strftime("%Y-%m-%d_%H-%M-%S")
        final = self._unique_path(base)
        self._final_path = final
        self._part_path = final.with_name(final.name + PART_SUFFIX)
        self._file = sf.SoundFile(
            self._part_path,
            mode="w",
            samplerate=self.sample_rate,
            channels=1,
            # Explicit: the ".wav.part" name hides the extension libsndfile
            # would otherwise infer the container from.
            format="WAV",
            subtype="PCM_16",
        )
        self._start_local = now
        self._segment_start_frames = self._total_frames
        self._frames_in_current = 0
        self._frames_since_flush = 0
        self._dropouts = []
        self._channel_events = []

        if self._ledger_origin_time is None:
            self._ledger_origin_time = now
            self._ledger_origin_frames = self._total_frames

        for event in self._pending_events:
            self.note_channel_event(event)
        self._pending_events = []
        for reason, frames in self._pending_dropouts:
            self.note_dropout(reason, frames)
        self._pending_dropouts = []

        # Provisional sidecar: a hard kill mid-segment would otherwise leave a
        # repaired .wav with no start time, session, or capture provenance.
        self._write_sidecar(frames=0, complete=False)

        log.info(
            "segment %d open: %s (%d frames, %.1fs%s)",
            self._segment_index, final.name, self._target_frames,
            self._target_frames / self.sample_rate,
            ", hour-aligned" if self._aligned_current else "",
        )

    def _target_for(self, now: datetime) -> tuple[int, bool]:
        """Frames for the segment starting at ``now``.

        With alignment on, the first segment is short so that it ends on a
        wall-clock boundary and every later file starts at :00:00. A sliver
        shorter than a second is rolled into a full segment instead.
        """
        if not self.align_to_hour or self._segment_index > 0:
            return self.segment_frames, False

        seconds_into_hour = now.minute * 60 + now.second + now.microsecond / 1e6
        to_boundary = self.segment_seconds - (seconds_into_hour % self.segment_seconds)
        frames = int(round(to_boundary * self.sample_rate))
        if frames < self.sample_rate or frames >= self.segment_frames:
            return self.segment_frames, False
        return frames, True

    def _unique_path(self, base: str) -> Path:
        candidate = self.output_dir / f"{base}.wav"
        suffix = 0
        while candidate.exists() or candidate.with_name(candidate.name + PART_SUFFIX).exists():
            suffix += 1
            candidate = self.output_dir / f"{base}_{suffix}.wav"
        return candidate

    def _finalize(self, *, complete: bool) -> None:
        assert self._file is not None and self._part_path and self._final_path
        frames = self._frames_in_current
        self._file.close()
        self._file = None

        # Sidecar first, then the rename: a .wav without .part always has its
        # metadata alongside it.
        self._write_sidecar(frames=frames, complete=complete)
        os.replace(self._part_path, self._final_path)

        self.segments_written.append(self._final_path)
        log.info(
            "segment %d done: %s — %d frames (%.2fs)%s%s",
            self._segment_index, self._final_path.name, frames, frames / self.sample_rate,
            "" if complete else " [INCOMPLETE]",
            f" {len(self._dropouts)} dropout(s)" if self._dropouts else "",
        )

        self._segment_index += 1
        self._contiguous_next = True
        self._part_path = None
        self._final_path = None
        self._frames_in_current = 0

    def _write_sidecar(self, *, frames: int, complete: bool) -> None:
        assert self._final_path is not None
        sidecar = self._build_sidecar(frames=frames, complete=complete)
        self._final_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")

    def _build_sidecar(self, *, frames: int, complete: bool) -> dict[str, Any]:
        assert self._start_local is not None and self._final_path is not None
        start_local = self._start_local
        offset = self._segment_start_frames

        ledger_start = None
        if self._ledger_origin_time is not None:
            seconds = (offset - self._ledger_origin_frames) / self.sample_rate
            ledger_start = (
                self._ledger_origin_time.timestamp() + seconds
            )
            ledger_start = datetime.fromtimestamp(ledger_start, tz=start_local.tzinfo).isoformat()

        stats = self.stats_provider() if self.stats_provider else {}
        fabricated = sum(d["frames"] for d in self._dropouts)
        return {
            "schema": SIDECAR_SCHEMA,
            "file": self._final_path.name,
            "start_local": start_local.isoformat(),
            "start_utc": start_local.astimezone(timezone.utc).isoformat(),
            "tz_offset": start_local.strftime("%z"),
            "start_from_frame_ledger": ledger_start,
            "frame_offset_in_session": offset,
            "sample_rate": self.sample_rate,
            "channels": 1,
            "subtype": "PCM_16",
            "frames": frames,
            "duration_s": frames / self.sample_rate,
            "session_id": self.session_id,
            "segment_index": self._segment_index,
            "contiguous_with_previous": self._contiguous_next,
            "aligned_to_hour": self._aligned_current,
            "dropouts": list(self._dropouts),
            "fabricated_frames": fabricated,
            "fabricated_ratio": (fabricated / frames) if frames else 0.0,
            "channel_events": list(self._channel_events),
            "complete": complete,
            "repaired": False,
            "sorinity_version": __version__,
            **self.capture_info,
            **stats,
        }

    def _guard_disk(self) -> None:
        if self.min_free_bytes <= 0:
            return
        free = shutil.disk_usage(self.output_dir).free
        if free < self.min_free_bytes:
            raise DiskSpaceExhausted(
                f"only {free / 1024**3:.1f} GiB free at {self.output_dir}, "
                f"need {self.min_free_bytes / 1024**3:.1f} GiB to open another segment"
            )
