"""Continuous recorder: one long-lived capture stream into back-to-back segments.

    python -m sorinity.recorder --list-devices
    python -m sorinity.recorder --device "USB PnP"
    python -m sorinity.recorder --device 2 --segment-seconds 10 --out /tmp/smoke
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

from .audio.capture import (
    DISCONTINUITY,
    PAD,
    CaptureSource,
    ContinuousCapture,
    SyntheticCapture,
)
from .audio.devices import NoPortAudio, choose_capture_rate, format_device_table, resolve_device
from .audio.resample import Resampler
from .audio.segmenter import DiskSpaceExhausted, SegmentWriter, new_session_id
from .config import (
    DEFAULT_BLOCKSIZE,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_OUTPUT_DIR,
    SEGMENT_SECONDS,
    RecorderConfig,
)
from .wavrepair import repair_orphans

log = logging.getLogger("sorinity")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sorinity.recorder",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list-devices", action="store_true", help="show capture devices and exit")
    parser.add_argument("--device", help="device index, name, or name substring")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="output directory")
    parser.add_argument(
        "--segment-seconds", type=float, default=SEGMENT_SECONDS,
        help="seconds of audio per segment (default 3600; shorten for testing)",
    )
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument("--blocksize", type=int, default=DEFAULT_BLOCKSIZE)
    parser.add_argument(
        "--no-align-to-hour", dest="align_to_hour", action="store_false",
        help="do not shorten the first segment to land later ones on the hour",
    )
    parser.add_argument(
        "--no-prefer-hw", dest="prefer_hw", action="store_false",
        help="allow a sound-server device when a hw: one also matches (not advised)",
    )
    parser.add_argument("--no-repair-orphans", dest="repair_orphans", action="store_false")
    parser.add_argument("--webos-host", help="TV address, to log channel/app labels into sidecars")
    parser.add_argument("--channel-poll-seconds", type=float, default=30.0)
    parser.add_argument(
        "--max-seconds", type=float,
        help="stop after this much audio (for smoke tests)",
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="record generated audio instead of a device (needs no hardware)",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
        stream=sys.stderr,
    )

    if args.list_devices:
        try:
            print(format_device_table())
        except NoPortAudio as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0

    cfg = RecorderConfig(
        device=args.device,
        output_dir=args.out,
        segment_seconds=args.segment_seconds,
        min_free_gb=args.min_free_gb,
        blocksize=args.blocksize,
        align_to_hour=args.align_to_hour,
        prefer_hw=args.prefer_hw,
        repair_orphans=args.repair_orphans,
        webos_host=args.webos_host,
        channel_poll_seconds=args.channel_poll_seconds,
        max_seconds=args.max_seconds,
    )
    try:
        return run(cfg, synthetic=args.synthetic)
    except NoPortAudio as exc:
        log.error("%s", exc)
        return 2
    except DiskSpaceExhausted as exc:
        log.error("stopping: %s", exc)
        return 3


def run(cfg: RecorderConfig, *, synthetic: bool = False) -> int:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.repair_orphans:
        # A hard kill leaves a .wav.part whose header was never finalized.
        repair_orphans(cfg.output_dir)

    if synthetic:
        capture: CaptureSource = SyntheticCapture(
            samplerate=cfg.sample_rate,
            total_frames=int((cfg.max_seconds or 30.0) * cfg.sample_rate),
            blocksize=cfg.blocksize,
        )
        capture_info = {
            "capture_device": "synthetic",
            "capture_rate": cfg.sample_rate,
            "capture_channels": 1,
            "resampled": False,
        }
        capture_rate = cfg.sample_rate
    else:
        device = resolve_device(cfg.device, prefer_hw=cfg.prefer_hw)
        choice = choose_capture_rate(device, target=cfg.sample_rate)
        capture = ContinuousCapture(
            device.index,
            choice.rate,
            choice.channels,
            blocksize=cfg.blocksize,
            queue_blocks=cfg.queue_blocks,
            stall_timeout=cfg.stall_timeout,
            device_name=device.name,
        )
        capture_info = {
            "capture_device": device.name,
            "capture_rate": choice.rate,
            "capture_channels": choice.channels,
            "resampled": choice.needs_resample,
        }
        capture_rate = choice.rate

    session_id = new_session_id()
    writer = SegmentWriter(
        cfg.output_dir,
        sample_rate=cfg.sample_rate,
        segment_frames=cfg.segment_frames,
        align_to_hour=cfg.align_to_hour,
        min_free_bytes=cfg.min_free_bytes,
        session_id=session_id,
        capture_info=capture_info,
        stats_provider=lambda: {
            "measured_input_rate_hz": capture.measured_rate_hz,
            "drift_ppm": capture.drift_ppm,
            "stream_loss_ratio": capture.loss_ratio,
        },
    )

    watcher = None
    if cfg.webos_host:
        from .metadata.channel import ChannelWatcher

        watcher = ChannelWatcher(cfg.webos_host, poll_seconds=cfg.channel_poll_seconds)

    def request_stop(signum, _frame):
        log.info("signal %s received; finishing the current segment", signal.Signals(signum).name)
        capture.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    log.info(
        "session %s: %s -> %s, %.0fs segments at %d Hz mono",
        session_id, capture_info["capture_device"], cfg.output_dir,
        cfg.segment_seconds, cfg.sample_rate,
    )

    capture.start()
    if watcher is not None:
        watcher.start()
    try:
        _pump(capture, writer, cfg, capture_rate, watcher)
    finally:
        if watcher is not None:
            watcher.stop()
        writer.close()
        close = getattr(capture, "close", None)
        if close is not None:
            close()

    frames = writer.total_frames
    log.info(
        "session %s done: %d segment(s), %d frames (%.1f min), drift %s, %.3f%% fabricated",
        session_id, len(writer.segments_written), frames, frames / cfg.sample_rate / 60,
        f"{capture.drift_ppm:+.1f} ppm" if capture.drift_ppm is not None else "unmeasured",
        capture.loss_ratio * 100,
    )
    return 0


def _pump(
    capture: CaptureSource,
    writer: SegmentWriter,
    cfg: RecorderConfig,
    capture_rate: int,
    watcher,
) -> None:
    resampler = Resampler(capture_rate, cfg.sample_rate)
    if not resampler.bypass:
        log.info("resampling %d Hz -> %d Hz (soxr HQ)", capture_rate, cfg.sample_rate)

    max_frames = int(cfg.max_seconds * cfg.sample_rate) if cfg.max_seconds else None

    for block in capture.blocks():
        if block.kind == DISCONTINUITY:
            # Drain the filter tail, break the timeline, then start fresh: a
            # flushed soxr stream cannot be reused.
            writer.write(resampler.flush())
            writer.break_continuity()
            resampler = Resampler(capture_rate, cfg.sample_rate)
            continue

        samples = resampler.process(block.samples)
        if block.kind == PAD:
            if samples.size:
                writer.write(samples, dropout_reason=block.reason)
            else:
                # Pad too short to survive resampling, or an unmeasurable loss.
                writer.note_dropout(block.reason or PAD, 0)
        else:
            writer.write(samples)

        if watcher is not None:
            for event in watcher.drain():
                writer.note_channel_event(event)

        if max_frames is not None and writer.total_frames >= max_frames:
            log.info("reached --max-seconds; stopping")
            capture.stop()
            break

    writer.write(resampler.flush())


if __name__ == "__main__":
    raise SystemExit(main())
