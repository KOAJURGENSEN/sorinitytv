"""Central configuration.

``SAMPLE_RATE`` is an invariant, not a preference: the EfficientAT head was trained
at 32 kHz, and feeding it audio captured at any other rate silently degrades the
features it produces. Everything downstream assumes 32 kHz mono.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Output rate for every recording. See module docstring before changing.
SAMPLE_RATE = 32000

#: Length of one segment, in seconds of *samples* (not of wall clock).
SEGMENT_SECONDS = 3600.0

#: 115_200_000 frames == one hour at 32 kHz.
SEGMENT_FRAMES = int(SAMPLE_RATE * SEGMENT_SECONDS)

#: Probed in order when the device refuses to open at SAMPLE_RATE directly.
CANDIDATE_CAPTURE_RATES = (48000, 44100, 96000)

DEFAULT_OUTPUT_DIR = Path("raw_recordings")
DEFAULT_MIN_FREE_GB = 10.0
#: 0 means "let PortAudio pick". Do not hardcode a large value: a blocksize at
#: or above the device's max ALSA PERIOD_SIZE leaves no room to double-buffer and
#: the stream xruns continuously. Measured on sof-hda-dsp (max period 4096):
#: blocksize=4096 overflowed on 19 of 20 callbacks and delivered a third of the
#: frames; blocksize=0 delivered every frame with zero overflows.
DEFAULT_BLOCKSIZE = 0
#: Blocks chosen by PortAudio are small, so hold more of them.
DEFAULT_QUEUE_BLOCKS = 512
DEFAULT_CHANNEL_POLL_SECONDS = 30.0

#: No audio for this long while the stream claims to be running means the device
#: went away (USB unplug, hub reset) and we should reconnect.
DEFAULT_STALL_TIMEOUT = 2.0


@dataclass
class RecorderConfig:
    """Everything the recorder needs. Tests shrink ``segment_seconds`` so the
    production defaults above stay untouched."""

    device: str | int | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    segment_seconds: float = SEGMENT_SECONDS
    sample_rate: int = SAMPLE_RATE
    min_free_gb: float = DEFAULT_MIN_FREE_GB
    blocksize: int = DEFAULT_BLOCKSIZE
    queue_blocks: int = DEFAULT_QUEUE_BLOCKS
    stall_timeout: float = DEFAULT_STALL_TIMEOUT
    align_to_hour: bool = True
    prefer_hw: bool = True
    repair_orphans: bool = True
    webos_host: str | None = None
    channel_poll_seconds: float = DEFAULT_CHANNEL_POLL_SECONDS
    max_seconds: float | None = None  # stop after this much audio; for smoke tests

    @property
    def segment_frames(self) -> int:
        return int(round(self.segment_seconds * self.sample_rate))

    @property
    def min_free_bytes(self) -> int:
        return int(self.min_free_gb * 1024**3)
