"""Repair WAV files whose header never got finalized.

A WAV stores its length only in its header, and libsndfile writes that length on
close. Kill the recorder hard — power cut, OOM, ``kill -9``, and with
``Restart=always`` that will happen — and the ``.wav.part`` on disk holds good
audio behind a header that claims the wrong size. The bytes are all there; only
two 32-bit fields are wrong.

Repair rewrites both from the real file size, trims any partial trailing frame,
promotes the ``.part`` to its final name, and marks the sidecar
``complete: false, repaired: true``.
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

PART_SUFFIX = ".part"


class NotARiffWave(ValueError):
    pass


@dataclass
class RepairResult:
    path: Path
    frames: int
    duration_s: float
    trimmed_bytes: int
    removed: bool = False


def _scan_chunks(fh, file_size: int) -> tuple[bytes, int, int]:
    """Return (fmt payload, data payload offset, declared data size)."""
    fh.seek(0)
    riff = fh.read(4)
    fh.seek(8)
    wave = fh.read(4)
    if riff != b"RIFF" or wave != b"WAVE":
        raise NotARiffWave(f"not a RIFF/WAVE file (got {riff!r}/{wave!r})")

    fmt_payload = b""
    offset = 12
    while offset + 8 <= file_size:
        fh.seek(offset)
        header = fh.read(8)
        if len(header) < 8:
            break
        chunk_id, chunk_size = struct.unpack("<4sI", header)
        payload = offset + 8
        if chunk_id == b"fmt ":
            fmt_payload = fh.read(min(chunk_size, max(0, file_size - payload)))
        elif chunk_id == b"data":
            return fmt_payload, payload, chunk_size
        # Chunks are word-aligned.
        offset = payload + chunk_size + (chunk_size & 1)
    raise NotARiffWave("no data chunk found")


def repair_wav(path: Path | str, *, remove_if_empty: bool = True) -> RepairResult:
    """Rewrite ``path``'s size fields from its actual length, in place.

    Also promotes ``name.wav.part`` to ``name.wav`` and updates the sidecar.
    """
    path = Path(path)
    file_size = path.stat().st_size

    with open(path, "r+b") as fh:
        fmt_payload, data_offset, declared = _scan_chunks(fh, file_size)
        block_align = struct.unpack_from("<H", fmt_payload, 12)[0] if len(fmt_payload) >= 14 else 2
        block_align = block_align or 2

        available = max(0, file_size - data_offset)
        usable = available - (available % block_align)
        trimmed = available - usable

        if trimmed:
            fh.truncate(data_offset + usable)
        fh.seek(data_offset - 4)
        fh.write(struct.pack("<I", usable))
        fh.seek(4)
        fh.write(struct.pack("<I", data_offset + usable - 8))
        fh.flush()

    frames = usable // block_align
    log.info(
        "repaired %s: data %d -> %d bytes (%d frames)%s",
        path.name, declared, usable, frames,
        f", trimmed {trimmed} partial byte(s)" if trimmed else "",
    )

    final = path
    if path.name.endswith(PART_SUFFIX):
        final = path.with_name(path.name[: -len(PART_SUFFIX)])

    if frames == 0 and remove_if_empty:
        path.unlink()
        final.with_suffix(".json").unlink(missing_ok=True)
        log.warning("%s held no audio frames; removed", path.name)
        return RepairResult(final, 0, 0.0, trimmed, removed=True)

    if final != path:
        path.replace(final)

    sidecar = final.with_suffix(".json")
    rate = struct.unpack_from("<I", fmt_payload, 4)[0] if len(fmt_payload) >= 8 else 0
    duration = frames / rate if rate else 0.0
    _update_sidecar(sidecar, final, frames, duration)
    return RepairResult(final, frames, duration, trimmed)


def _update_sidecar(sidecar: Path, wav: Path, frames: int, duration: float) -> None:
    data: dict = {}
    if sidecar.exists():
        try:
            data = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            log.warning("%s was unreadable; rewriting what we can", sidecar.name)
    data.update(
        {
            "file": wav.name,
            "frames": frames,
            "duration_s": duration,
            "complete": False,
            "repaired": True,
        }
    )
    sidecar.write_text(json.dumps(data, indent=2) + "\n")


def repair_orphans(directory: Path | str) -> list[RepairResult]:
    """Repair ``.wav.part`` files left behind by a previous process."""
    directory = Path(directory)
    results = []
    for part in sorted(directory.glob("*.wav" + PART_SUFFIX)):
        try:
            results.append(repair_wav(part))
        except (NotARiffWave, OSError) as exc:
            log.error("could not repair %s: %s", part.name, exc)
    if results:
        log.warning("repaired %d orphaned segment(s) from a previous run", len(results))
    return results
