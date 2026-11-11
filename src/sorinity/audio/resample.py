"""Streaming resample to 32 kHz.

Resampling happens block by block on a live stream, so the resampler has to carry
filter state across block boundaries — a stateless per-block call leaves a
discontinuity at every seam. ``soxr.ResampleStream`` does exactly that and is
high quality, so we do not hand-roll a polyphase filter here.

Downmix to mono happens *before* resampling (see ``capture.downmix_to_mono``):
resampling is linear, so mixing first is equivalent and halves the work.
"""

from __future__ import annotations

import numpy as np
import soxr

from ..config import SAMPLE_RATE

EMPTY = np.empty(0, dtype=np.int16)


class Resampler:
    """Converts mono int16 blocks from ``in_rate`` to ``out_rate``.

    When the rates already match the resampler is a pass-through, so natively
    captured 32 kHz audio reaches disk bit-identical to what the device produced.
    """

    def __init__(self, in_rate: int, out_rate: int = SAMPLE_RATE, quality: str = "HQ") -> None:
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self._stream = (
            None
            if self.in_rate == self.out_rate
            else soxr.ResampleStream(
                self.in_rate, self.out_rate, 1, dtype="int16", quality=quality
            )
        )

    @property
    def bypass(self) -> bool:
        return self._stream is None

    @property
    def ratio(self) -> float:
        return self.out_rate / self.in_rate

    def process(self, block: np.ndarray) -> np.ndarray:
        """Resample one block, returning however many output frames are ready."""
        if self._stream is None:
            return block
        if block.size == 0:
            return EMPTY
        return self._stream.resample_chunk(block)

    def flush(self) -> np.ndarray:
        """Drain the filter tail. Call once, at shutdown."""
        if self._stream is None:
            return EMPTY
        return self._stream.resample_chunk(EMPTY, last=True)
