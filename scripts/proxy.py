#!/usr/bin/env python3
"""Build small listening copies of the recordings, for labelling by ear.

    scripts/proxy.py                              # raw_recordings/ -> proxies/
    scripts/proxy.py raw_recordings proxies --jobs 5 --skip-existing

A proxy is an Ogg Vorbis copy at ~45 kbps: 230 MB/hr becomes 20 MB/hr, so a
227-hour corpus fits in ~4 GB and can live on the laptop where Audacity and a
human are. The WAVs never move. Labels are timestamps, and timestamps taken off
a proxy apply to the WAV unchanged -- which is only true because of the two
properties this script enforces.

**Vorbis, not Opus.** Vorbis encodes at the source rate; Opus accepts only
8/12/16/24/48 kHz and would force a 32 kHz -> 48 kHz conversion. Rate conversion
is where timeline drift comes from, so the format that needs none is the format
that cannot drift. Measured here, Opus also came out *larger* (61 kbps vs 45)
and 2.3x slower, because libsndfile exposes no Opus bitrate control.

**Sample-exact or it is not written.** Ogg stamps an absolute granule position
on every page, so the decoded length is transmitted rather than inferred, and a
proxy comes back with byte-for-byte the same frame count as its source. That is
checked per file, and a mismatch deletes the proxy and fails: a proxy whose
timeline has slipped would silently shift every label taken from it, which is
the one failure here that is worse than having no proxy at all.

Proxies are deliberately *not* written beside the WAVs, and keep a non-`.wav`
extension, so ``dataset.index.load_segments`` cannot pick one up as audio.
Never extract features from a proxy: lossy coding rewrites peak structure, and
``propose.py`` scores breaks on crest factor.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf

#: libsndfile's scale: 0.0 = least compression, 1.0 = most. 1.0 measures 45 kbps
#: on this material, and the envelope still tracks the WAV to 0.12 dB.
COMPRESSION = 1.0

#: Frames per read. ~32 s at 32 kHz; small enough that memory stays flat on the
#: Jetson's 7 GB with several workers, large enough that the loop is not the cost.
BLOCK = 1 << 20


class ProxyError(RuntimeError):
    """A proxy that cannot be trusted to carry labels. Never left on disk."""


def build_proxy(wav: Path, dst: Path, *, compression: float = COMPRESSION) -> tuple[int, int]:
    """Encode one WAV. Returns ``(source_frames, proxy_bytes)``.

    Writes ``dst.part`` and renames on success, mirroring ``SegmentWriter``: an
    interrupted run then leaves no file that ``--skip-existing`` would mistake
    for finished work.
    """
    part = dst.with_suffix(dst.suffix + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sf.SoundFile(wav) as src:
            expected, rate = src.frames, src.samplerate
            with sf.SoundFile(
                part, "w", rate, src.channels,
                format="OGG", subtype="VORBIS", compression_level=compression,
            ) as out:
                while True:
                    block = src.read(BLOCK, dtype="int16")
                    if not len(block):
                        break
                    out.write(block)

        got = sf.info(part)
        if got.frames != expected:
            raise ProxyError(
                f"{wav.name}: proxy is {got.frames} frames, source is {expected} "
                f"({got.frames - expected:+d}, {(got.frames - expected) / rate * 1e3:+.3f} ms) "
                f"-- labels taken from it would be shifted"
            )
        if got.samplerate != rate:
            raise ProxyError(f"{wav.name}: proxy is {got.samplerate} Hz, source is {rate} Hz")

        size = part.stat().st_size
        part.replace(dst)
        return expected, size
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _job(args: tuple[str, str, float]) -> tuple[str, int, int, float, str | None]:
    wav, dst, compression = Path(args[0]), Path(args[1]), args[2]
    t0 = time.monotonic()
    try:
        frames, size = build_proxy(wav, dst, compression=compression)
        return wav.name, frames, size, time.monotonic() - t0, None
    except Exception as exc:
        return wav.name, 0, 0, time.monotonic() - t0, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", nargs="?", default="raw_recordings", type=Path)
    parser.add_argument("out_dir", nargs="?", default="proxies", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel encodes")
    parser.add_argument("--skip-existing", action="store_true",
                        help="leave already-built proxies alone (resumable)")
    parser.add_argument("--compression", type=float, default=COMPRESSION,
                        help="0.0 least .. 1.0 most (default %(default)s)")
    parser.add_argument("--limit", type=int, help="only the first N, for a trial run")
    args = parser.parse_args()

    # Be a polite background job: the recorder is realtime-sensitive and may
    # start at any moment under Restart=always.
    try:
        os.nice(19)
    except OSError:
        pass

    # `.wav.part` is the live segment: incomplete, and `wavrepair` will change
    # its length later, so a proxy of it would go stale. Same guard load_segments uses.
    wavs = [p for p in sorted(args.directory.glob("*.wav")) if not p.name.endswith(".wav.part")]
    if not wavs:
        print(f"no finished .wav in {args.directory}")
        return 1

    todo = []
    for wav in wavs:
        dst = args.out_dir / f"{wav.stem}.ogg"
        if args.skip_existing and dst.exists():
            continue
        todo.append((str(wav), str(dst), args.compression))
    if args.limit:
        todo = todo[: args.limit]

    src_bytes = sum(Path(w).stat().st_size for w, _, _ in todo)
    print(f"{len(wavs)} recording(s), {len(todo)} to encode "
          f"({src_bytes / 1e9:.1f} GB in), {args.jobs} job(s), compression {args.compression}")
    if not todo:
        print("nothing to do")
        return 0

    done = failed = out_bytes = 0
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(_job, t) for t in todo]
        for fut in as_completed(futures):
            name, frames, size, secs, err = fut.result()
            done += 1
            if err:
                failed += 1
                print(f"  ! [{done}/{len(todo)}] {err}")
                continue
            out_bytes += size
            hours = frames / 32000 / 3600
            print(f"  + [{done}/{len(todo)}] {name}  {size / 1e6:5.1f} MB  "
                  f"{size * 8 / (frames / 32000) / 1000:3.0f} kbps  {hours:.2f} h  {secs:4.1f}s")

    elapsed = time.monotonic() - t0
    print(f"\n{done - failed} proxy/proxies in {elapsed / 60:.1f} min")
    if out_bytes:
        print(f"  {src_bytes / 1e9:.1f} GB -> {out_bytes / 1e9:.2f} GB  "
              f"({src_bytes / out_bytes:.1f}x smaller)")
    if failed:
        print(f"  {failed} FAILED -- those proxies were not written")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
