"""Pair segments with their sidecars and say which steps are trainable.

Three contract rules drive the whole module, all from CLAUDE.md:

* **A ``.wav`` without a ``.part`` suffix is complete and has its sidecar.**
  ``SegmentWriter._finalize`` writes the JSON and *then* renames the audio, so
  keying on ``*.wav`` is atomic. Globbing ``*.json`` is not: the sidecar has no
  ``.part`` form, it exists from the moment a segment opens, so the live
  segment's card is always present while its audio is still ``.wav.part``.
  ``*.flac`` is accepted the same way: ``training_data/recording/`` holds the
  same segments losslessly compressed, decoded on the fly as they are read.

* **Never join across a ``session_id`` boundary or a false
  ``contiguous_with_previous``.** ``Restart=always`` means a restart is a real
  gap in the audio, however continuous the filenames look.

* **Mask every padded region before training.** Padded silence is fabricated,
  and a silence dip is the single strongest boundary cue for commercial
  detection -- so an unmasked pad is a *fake* transition that a model will
  learn with enthusiasm.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import soundfile as sf

#: Unknown-extent losses get a wider guard than measured ones: ``frames: 0``
#: means something was lost here but nobody could measure how much, so the
#: neighbourhood is suspect rather than just the span.
DEFAULT_GUARD_S = 1.0
DEFAULT_UNKNOWN_GUARD_S = 15.0

#: Audio a segment may be stored as. FLAC is lossless, so it decodes to exactly
#: the int16 samples the recorder wrote; soundfile decodes it as it streams.
AUDIO_SUFFIXES = (".wav", ".flac")

#: ``channel_events`` carry *observation* time from polling the TV, so a change
#: is only localized to within one poll interval.
CHANNEL_SLOP_S = 30.0


@dataclass
class Dropout:
    """One recorded loss within a segment, in output (32 kHz) frames.

    ``frames == 0`` is not "nothing happened" -- it means the backend gave no
    usable ADC timestamps, so the extent is unknown and *nothing was padded*.
    """

    offset_frames: int
    frames: int
    reason: str

    @property
    def measured(self) -> bool:
        return self.frames > 0


@dataclass
class Segment:
    #: The segment's audio: the recorder's ``.wav``, or a ``.flac`` of it.
    audio: Path
    sidecar: Path
    card: dict
    #: From ``sf.info``, which is authoritative: a repaired segment's sidecar
    #: can disagree, and ``wavrepair`` trims a partial trailing frame.
    frames: int
    start_local: datetime
    session_id: str
    segment_index: int
    contiguous_with_previous: bool
    frame_offset_in_session: int
    dropouts: list[Dropout] = field(default_factory=list)
    #: Recomputed from ``dropouts`` and ``frames``; never read from the card,
    #: because ``wavrepair`` changes the denominator without updating it.
    fabricated_ratio: float = 0.0
    channel: str | None = None

    @property
    def wav(self) -> Path:
        """Deprecated name for :attr:`audio`, from before FLAC was accepted."""
        return self.audio

    @property
    def stem(self) -> str:
        return self.audio.stem

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate

    @property
    def sample_rate(self) -> int:
        return int(self.card.get("sample_rate", 32000))

    @property
    def fabricated_frames(self) -> int:
        return sum(d.frames for d in self.dropouts)

    def read(self) -> np.ndarray:
        """The whole segment as 1-D int16. 230 MB for an hour -- prefer
        ``features.stft.iter_blocks`` for anything streaming."""
        data, _ = sf.read(self.audio, dtype="int16", always_2d=False)
        return data

    def n_steps(self, step_frames: int) -> int:
        """Whole steps only. A partial trailing step (short ``aligned_to_hour``
        first segments, repaired tails) is dropped rather than zero-padded."""
        return int(self.frames // step_frames)


@dataclass
class Run:
    """A maximal stretch of segments that is safe to concatenate."""

    session_id: str
    segments: list[Segment]

    @property
    def frames(self) -> int:
        return sum(s.frames for s in self.segments)

    @property
    def channels(self) -> set[str]:
        return {s.channel for s in self.segments if s.channel}


def load_cards(directory: Path) -> list[dict]:
    """Every readable sidecar, sorted by filename, each tagged with ``_path``.

    Sidecar-only and deliberately permissive -- this is the health-check view.
    Use :func:`load_segments` for anything that needs the audio to exist.
    """
    cards: list[dict] = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            card = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"  ! unreadable sidecar: {path.name}")
            continue
        card["_path"] = path
        cards.append(card)
    return cards


def _parse_dropouts(card: dict, frames: int) -> list[Dropout]:
    """Clip to the real length and drop anything past the end.

    ``wavrepair._update_sidecar`` rewrites only ``file``, ``frames``,
    ``duration_s``, ``complete`` and ``repaired`` -- so after a trim, a dropout
    can sit beyond the end of the audio that survived.
    """
    out: list[Dropout] = []
    for raw in card.get("dropouts") or []:
        offset = int(raw.get("offset_frames", 0))
        extent = int(raw.get("frames", 0))
        reason = str(raw.get("reason", "unknown"))
        if offset >= frames:
            continue
        if extent:
            extent = min(extent, frames - offset)
        out.append(Dropout(offset_frames=offset, frames=extent, reason=reason))
    return out


def load_segments(directory: Path, *, require_complete: bool = True) -> list[Segment]:
    """Finished segments paired with their sidecars, in wall-clock order.

    Keyed on the audio (``*.wav`` or ``*.flac``) so the in-progress
    ``.wav.part`` is skipped and every returned segment is guaranteed to have
    its card.

    A card still marked incomplete is accepted when its ``frames`` equals the
    audio's real length: the sidecar then describes exactly the samples on
    disk, which is what ``complete`` exists to vouch for. (A recorder stopped
    mid-hour finalizes a short segment this way.) If they disagree, the
    segment needs ``scripts/repair_wav.py`` first and is skipped.
    """
    directory = Path(directory)
    segments: list[Segment] = []
    found = sorted(p for suffix in AUDIO_SUFFIXES for p in directory.glob(f"*{suffix}"))
    stems = [p.stem for p in found]
    for path in found:
        if stems.count(path.stem) > 1:
            raise ValueError(
                f"{path.stem} is in {directory} as both .wav and .flac; keep one"
            )
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            print(f"  ! {path.name} has no sidecar; skipping")
            continue
        try:
            card = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            print(f"  ! unreadable sidecar: {sidecar.name}; skipping {path.name}")
            continue

        frames = int(sf.info(path).frames)
        if frames <= 0:
            continue
        vouched = (
            card.get("complete", False)
            or card.get("repaired", False)
            or int(card.get("frames", -1)) == frames
        )
        if require_complete and not vouched:
            print(f"  ! {path.name} is incomplete and unrepaired; skipping")
            continue

        start_raw = card.get("start_local")
        if not start_raw:
            print(f"  ! {path.name} has no start_local; skipping")
            continue

        dropouts = _parse_dropouts(card, frames)
        fabricated = sum(d.frames for d in dropouts)
        segments.append(
            Segment(
                audio=path,
                sidecar=sidecar,
                card=card,
                frames=frames,
                start_local=datetime.fromisoformat(start_raw),
                session_id=str(card.get("session_id", "")),
                segment_index=int(card.get("segment_index", 0)),
                contiguous_with_previous=bool(card.get("contiguous_with_previous", False)),
                frame_offset_in_session=int(card.get("frame_offset_in_session", 0)),
                dropouts=dropouts,
                fabricated_ratio=fabricated / frames,
            )
        )
    segments.sort(key=lambda s: (s.session_id, s.segment_index))
    return segments


def runs(segments: Iterable[Segment]) -> list[Run]:
    """Split into stretches that are safe to concatenate.

    A new run starts on a ``session_id`` change, on a false
    ``contiguous_with_previous``, or on a gap in ``segment_index`` (a segment
    we were never given, e.g. a selective transfer).
    """
    out: list[Run] = []
    current: list[Segment] = []
    previous: Segment | None = None

    for seg in sorted(segments, key=lambda s: (s.session_id, s.segment_index)):
        starts_run = (
            previous is None
            or seg.session_id != previous.session_id
            or not seg.contiguous_with_previous
            or seg.segment_index != previous.segment_index + 1
            or seg.frame_offset_in_session
            != previous.frame_offset_in_session + previous.frames
        )
        if starts_run and current:
            out.append(Run(session_id=current[0].session_id, segments=current))
            current = []
        current.append(seg)
        previous = seg

    if current:
        out.append(Run(session_id=current[0].session_id, segments=current))
    return out


def usable_mask(
    seg: Segment,
    *,
    step_frames: int,
    guard_s: float = DEFAULT_GUARD_S,
    unknown_guard_s: float = DEFAULT_UNKNOWN_GUARD_S,
) -> np.ndarray:
    """``True`` where a step is safe to train or score on.

    Masked, in order of how badly they would mislead a boundary detector:

    * **Padded regions, plus ``guard_s`` either side.** The pad itself is
      fabricated silence; its *edges* are fabricated transients, which is the
      part a commercial detector would latch onto.
    * **Unknown-extent losses (``frames == 0``), ``+/- unknown_guard_s``.**
      Nothing was padded, but we cannot say how much audio went missing, so the
      neighbourhood cannot be trusted either.
    * **The first ``guard_s`` of a non-contiguous segment.** The timeline broke
      immediately before it; whatever is at the seam is an artifact.
    * **``+/- CHANNEL_SLOP_S`` around a channel change**, because
      ``observed_utc`` is when we *noticed*, not when it happened.
    """
    n = seg.n_steps(step_frames)
    mask = np.ones(n, dtype=bool)
    if n == 0:
        return mask

    guard = guard_s * seg.sample_rate
    unknown_guard = unknown_guard_s * seg.sample_rate

    def kill(lo_frames: float, hi_frames: float) -> None:
        lo = int(np.floor(lo_frames / step_frames))
        hi = int(np.ceil(hi_frames / step_frames))
        mask[max(lo, 0) : min(hi, n)] = False

    for drop in seg.dropouts:
        if drop.measured:
            kill(drop.offset_frames - guard, drop.offset_frames + drop.frames + guard)
        else:
            kill(drop.offset_frames - unknown_guard, drop.offset_frames + unknown_guard)

    if not seg.contiguous_with_previous:
        kill(0, guard)

    for event in seg.card.get("channel_events") or []:
        at = event.get("offset_frames")
        if at is None:
            continue
        slop = CHANNEL_SLOP_S * seg.sample_rate
        kill(at - slop, at + slop)

    return mask


# --- channel attribution -------------------------------------------------
#
# `channel_events` is empty across every session recorded so far (the webOS
# watcher was never pointed at the TV), so the hand-written program log is the
# only channel source we actually have. Format, one entry per line:
#
#     11/11 10:00 : History Channel - WWII With Tom Hanks
#
# Each entry sets the channel from that moment until the next entry. A line
# that carries no parseable time (e.g. `11/11 -11/12 ??`) marks the channel as
# *unknown* from one hour after the previous entry -- deliberately conservative,
# since mislabelling a channel silently corrupts a grouped split.

_LOG_ENTRY = re.compile(
    r"^\s*(?P<month>\d{1,2})/(?P<day>\d{1,2})\s+"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*:\s*(?P<rest>.+?)\s*$"
)
_LOG_DATE_ONLY = re.compile(r"^\s*(?P<month>\d{1,2})/(?P<day>\d{1,2})\b")


def read_program_log(path: Path, *, year: int, tz: timezone) -> list[tuple[datetime, str | None]]:
    """Parse the program log into ``(starts_at, channel | None)``, sorted.

    ``channel`` is ``None`` for an explicit unknown stretch. Times are returned
    tz-aware in ``tz`` -- the log is local wall clock, which is the whole reason
    this function needs a timezone at all.
    """
    markers: list[tuple[datetime, str | None]] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        match = _LOG_ENTRY.match(line)
        if match:
            when = datetime(
                year,
                int(match["month"]),
                int(match["day"]),
                int(match["hour"]),
                int(match["minute"]),
                tzinfo=tz,
            )
            rest = match["rest"]
            if "??" in rest:
                markers.append((when, None))
            else:
                # "Channel - Program" -> channel; a bare "Bloomberg" is fine too.
                markers.append((when, rest.split(" - ", 1)[0].strip() or None))
            continue

        # No time on this line. If it names a date at all, treat it as "channel
        # becomes unknown", starting an hour after whatever preceded it.
        if _LOG_DATE_ONLY.match(line) and markers:
            markers.append((markers[-1][0] + timedelta(hours=1), None))

    markers.sort(key=lambda t: t[0])
    return markers


def _reference_tz(segments: Iterable[Segment]) -> timezone:
    """The timezone the program log was written in.

    Early sessions ran before the Jetson had a timezone configured and recorded
    ``tz_offset: +0000``. Those instants are still *correct* -- NTP was fine,
    only the display offset was missing -- so converting every segment into the
    most common non-UTC offset recovers true local wall time for all of them.
    """
    offsets = [
        s.start_local.utcoffset()
        for s in segments
        if s.start_local.utcoffset() not in (None, timedelta(0))
    ]
    if not offsets:
        return timezone.utc
    most_common = max(set(offsets), key=offsets.count)
    return timezone(most_common)


def resolve_channels(
    segments: Iterable[Segment],
    *,
    history: Path | None = None,
    tz: timezone | None = None,
) -> list[Segment]:
    """Attach ``channel`` to each segment from the program log, in place.

    A segment is attributed by its **midpoint**, not its start: segments open
    about a second before the hour (the capture crystal's ppm error accumulates
    against the wall clock, on purpose) and a start-time lookup would land them
    in the previous log entry.
    """
    segments = list(segments)
    if history is None or not Path(history).exists():
        return segments

    tz = tz or _reference_tz(segments)
    year = min(s.start_local for s in segments).astimezone(tz).year if segments else 1970
    markers = read_program_log(history, year=year, tz=tz)
    if not markers:
        return segments

    times = [m[0] for m in markers]
    for seg in segments:
        midpoint = (seg.start_local + timedelta(seconds=seg.duration_s / 2)).astimezone(tz)
        index = np.searchsorted(times, midpoint, side="right") - 1
        seg.channel = markers[index][1] if index >= 0 else None
    return segments
