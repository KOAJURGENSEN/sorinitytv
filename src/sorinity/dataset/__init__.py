"""Reading ``raw_recordings/`` back out, honestly.

Everything here is about the data contract in CLAUDE.md and nothing about
models. The recorder goes to great lengths to record *where it lied* (padded
silence) and *where the timeline broke*; this package is where a consumer
actually acts on that, rather than trusting the audio.
"""

from __future__ import annotations

from .labels import (
    AD,
    SWEPT,
    Interval,
    LabelError,
    LabelFile,
    read_audacity,
    read_labels,
    targets,
    write_labels,
)
from .index import (
    Dropout,
    Run,
    Segment,
    load_cards,
    load_segments,
    resolve_channels,
    runs,
    usable_mask,
)

__all__ = [
    "AD",
    "SWEPT",
    "Dropout",
    "Interval",
    "LabelError",
    "LabelFile",
    "read_audacity",
    "read_labels",
    "targets",
    "write_labels",
    "Run",
    "Segment",
    "load_cards",
    "load_segments",
    "resolve_channels",
    "runs",
    "usable_mask",
]
