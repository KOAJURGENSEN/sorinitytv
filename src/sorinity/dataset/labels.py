"""Audacity region labels in, per-step targets out.

Labelling convention, which the parser enforces rather than assumes:

* **One region per ad *break*, not per ad.** The classifier's target literally
  is "inside a break", so a spot boundary inside a pod is not a class
  transition and carries no signal; and the fingerprint cache enrols
  offset-invariant blocks, so it does not need spot boundaries either.

* **Region labels, never point markers.** Select the break, then ``Ctrl+B``;
  Audacity exports ``start \\t end \\t text`` with both boundaries on one line.
  A paired-point scheme ("break 1 start" / "break 1 end") breaks silently --
  one dropped marker shifts every later pairing -- so a point label here is an
  error, not an extent to guess at.

* **Only ``ad`` is labelled.** Content is the complement.

* **Unlabelled is not content unless it was reviewed.** A ``swept`` region
  records how far the human actually got. Outside it, steps are *masked*.
  Without this an abandoned hour teaches the model that a block of real
  commercials is content, which is the worst possible label error here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AD = "ad"
SWEPT = "swept"

#: Audacity writes a point label with start == end.
_POINT_EPS = 1e-6


class LabelError(ValueError):
    """A label file that cannot be trusted. Never silently repaired."""


@dataclass
class Interval:
    start_s: float
    end_s: float
    label: str = AD

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class LabelFile:
    #: Stem of the segment this annotates, e.g. ``2026-11-11_11-59-58``.
    segment: str
    channel: str | None = None
    intervals: list[Interval] = field(default_factory=list)
    #: Ranges the human actually reviewed. Empty means "the whole file".
    swept: list[tuple[float, float]] = field(default_factory=list)
    #: Line numbers of point labels skipped by ``read_audacity(ignore_points=True)``.
    #: Not persisted: it describes the source file, not the labels.
    ignored_points: list[int] = field(default_factory=list)

    @property
    def ad_seconds(self) -> float:
        return sum(i.duration_s for i in self.intervals if i.label == AD)

    def to_json(self) -> dict:
        return {
            "segment": self.segment,
            "channel": self.channel,
            "intervals": [
                {"start_s": i.start_s, "end_s": i.end_s, "label": i.label}
                for i in self.intervals
            ],
            "swept": [list(s) for s in self.swept],
        }

    @classmethod
    def from_json(cls, raw: dict) -> "LabelFile":
        return cls(
            segment=raw["segment"],
            channel=raw.get("channel"),
            intervals=[
                Interval(float(i["start_s"]), float(i["end_s"]), i.get("label", AD))
                for i in raw.get("intervals", [])
            ],
            swept=[(float(a), float(b)) for a, b in raw.get("swept", [])],
        )


def read_audacity(path: Path, *, ignore_points: bool = False) -> LabelFile:
    """Parse one exported Audacity label track.

    Rejects point labels loudly: an extent we would have to invent is exactly
    the kind of quiet corruption this whole module exists to prevent.

    ``ignore_points=True`` drops them instead, for a corpus whose convention is
    that a point is a stray click and never a break (``training_data/``, as the
    mn10+GRU notebook reads it). Nothing is invented either way; the dropped
    line numbers are kept on ``LabelFile.ignored_points`` so callers can say so.
    """
    path = Path(path)
    intervals: list[Interval] = []
    swept: list[tuple[float, float]] = []
    points: list[int] = []

    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        # Audacity appends a "\<low>\t<high>" line for labels carrying a
        # frequency range. It annotates the previous label; ignore it.
        if line.startswith("\\"):
            continue

        fields = line.split("\t")
        if len(fields) < 2:
            raise LabelError(f"{path.name}:{lineno}: expected tab-separated start/end, got {line!r}")
        try:
            start, end = float(fields[0]), float(fields[1])
        except ValueError as exc:
            raise LabelError(f"{path.name}:{lineno}: unparseable times in {line!r}") from exc

        text = (fields[2] if len(fields) > 2 else "").strip().lower()

        if abs(end - start) <= _POINT_EPS:
            points.append(lineno)
            continue
        if end < start:
            start, end = end, start

        if text == SWEPT:
            swept.append((start, end))
        elif text in ("", AD):
            # An untyped region is an ad: that is the only thing we mark.
            intervals.append(Interval(start, end, AD))
        else:
            raise LabelError(
                f"{path.name}:{lineno}: unknown label {text!r}; expected {AD!r} or {SWEPT!r}"
            )

    if points and not ignore_points:
        raise LabelError(
            f"{path.name}: {len(points)} point label(s) at line(s) "
            f"{', '.join(map(str, points[:5]))} -- select the break and press Ctrl+B "
            f"to make a region label with a start and an end"
        )

    intervals.sort(key=lambda i: i.start_s)
    for a, b in zip(intervals, intervals[1:]):
        if b.start_s < a.end_s:
            raise LabelError(
                f"{path.name}: ad regions overlap ({a.start_s:.2f}-{a.end_s:.2f} and "
                f"{b.start_s:.2f}-{b.end_s:.2f}); one region per break"
            )

    return LabelFile(
        segment=path.stem,
        intervals=intervals,
        swept=sorted(swept),
        ignored_points=points,
    )


def read_labels(path: Path) -> dict[str, LabelFile]:
    """Load the JSONL label store, keyed by segment stem."""
    out: dict[str, LabelFile] = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            label_file = LabelFile.from_json(json.loads(line))
            out[label_file.segment] = label_file
    return out


def write_labels(path: Path, files: dict[str, LabelFile]) -> None:
    lines = [json.dumps(f.to_json(), sort_keys=True) for _, f in sorted(files.items())]
    Path(path).write_text("\n".join(lines) + "\n")


def targets(
    label_file: LabelFile,
    *,
    n_steps: int,
    step_s: float,
    duration_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(y, labeled)`` on the feature grid.

    ``y[i]`` is 1 when the centre of step ``i`` falls inside an ad region.
    Labelling by centre rather than by overlap keeps a boundary-straddling step
    unambiguous, and keeps predicted and true transitions on the same grid so
    the event metrics compare like with like.

    ``labeled[i]`` is False outside every ``swept`` range -- unreviewed audio is
    unknown, not content.
    """
    centres = (np.arange(n_steps, dtype=np.float64) + 0.5) * step_s

    y = np.zeros(n_steps, dtype=np.int8)
    for interval in label_file.intervals:
        if interval.label == AD:
            y[(centres >= interval.start_s) & (centres < interval.end_s)] = 1

    if label_file.swept:
        labeled = np.zeros(n_steps, dtype=bool)
        for start, end in label_file.swept:
            labeled |= (centres >= start) & (centres < end)
    else:
        # No `swept` region means the whole file was reviewed.
        horizon = duration_s if duration_s is not None else n_steps * step_s
        labeled = centres < horizon

    return y, labeled
