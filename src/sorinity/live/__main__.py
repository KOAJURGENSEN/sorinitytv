"""Run the forest detector on live audio, or replay a recording through it.

    # Replay an hour at full speed: the quick check that a bundle works
    python -m sorinity.live --file training_data/recording/2026-11-11_16-59-54.flac

    # Live from the capture device, dry run: prints decisions, touches nothing
    python -m sorinity.live --device "USB PnP"

    # Live, and actually mute the TV
    SORINITY_WEBOS_KEY=<key> python -m sorinity.live --device "USB PnP" --mute 10.0.0.114

    # A bundle that stacks the mn10 GRU also needs the GRU export (pip install -e '.[gru]')
    hf download kdawgydawg/sorinity-training-data --repo-type dataset --include 'gru/latest/*' --local-dir hf
    python -m sorinity.live --device "USB PnP" --gru hf/gru/latest

Capture is opened exactly as the recorder opens it (prefer ``hw:``, resample
with soxr when the device cannot do 32 kHz natively), and the capture layer's
padded losses are masked rather than believed. Note that the recorder and this
both open the device: run one or the other until they share a stream.

With ``--mute``, the TV is only told when the decision *changes*, and it is
always unmuted on exit if this process muted it -- a crash must not leave the
TV silent.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..config import DEFAULT_BLOCKSIZE, DEFAULT_QUEUE_BLOCKS, DEFAULT_STALL_TIMEOUT, SAMPLE_RATE
from ..webos_key import read_key, save_key
from .bundle import BundleError, DetectorBundle
from .detector import LiveForestDetector, StepDecision

log = logging.getLogger("sorinity.live")


class TvMute:
    """webOS mute, driven from the audio thread without blocking it."""

    def __init__(self, host: str, key: str | None) -> None:
        from aiowebostv import WebOsClient

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        async def make():
            # aiowebostv binds the client to the running loop in __init__
            # (asyncio.get_running_loop()), so it must be built on that loop's thread.
            return WebOsClient(host, client_key=key)

        self._client = self._call(make(), timeout=15)
        self._call(self._client.connect(), timeout=15)
        if not key:
            # First pairing: the prompt on the TV was just accepted. Keep the key so
            # this never has to happen (or be handled by anyone) again.
            log.warning("paired with the TV; key saved to %s", save_key(self._client.client_key))
        self.muted: bool | None = None

    def _call(self, coro, timeout: float | None = None):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout) if timeout else future

    def set(self, muted: bool) -> None:
        if muted == self.muted:
            return
        self.muted = muted

        async def apply():
            try:
                if not self._client.is_connected():
                    await self._client.connect()
                await self._client.set_mute(muted)
                log.info("TV %s", "MUTED" if muted else "unmuted")
            except Exception as exc:   # the TV may be off or asleep; keep detecting
                log.error("could not %s the TV: %s", "mute" if muted else "unmute", exc)
                self.muted = None      # unknown: retry on the next change

        self._call(apply())

    def close(self) -> None:
        try:
            if self.muted is not False:
                self._call(self._client.set_mute(False), timeout=5)
            self._call(self._client.disconnect(), timeout=5)
        except Exception as exc:
            log.error("closing the TV connection: %s", exc)
        self._loop.call_soon_threadsafe(self._loop.stop)


class Reporter:
    def __init__(self, every: int, mute: TvMute | None) -> None:
        self.every = every
        self.mute = mute
        self.steps = 0
        self.muted_steps = 0
        self.compute_s = 0.0
        self._last_muted = 0

    def __call__(self, decisions: list[StepDecision]) -> None:
        for d in decisions:
            self.steps += 1
            self.muted_steps += d.muted
            changed = d.muted != self._last_muted
            self._last_muted = d.muted
            if changed or (self.every and d.step % self.every == 0):
                stamp = time.strftime("%H:%M:%S", time.gmtime(d.end_s))
                flag = ("MUTE  " if d.muted else "unmute") if changed else ("muted " if d.muted else "      ")
                gru = "" if d.p_gru is None else f"  p_gru={d.p_gru:.3f}"
                print(f"{stamp}  p_forest={d.p_forest:.3f}{gru}  p_ad={d.p_ad:.3f}  "
                      f"ad={d.ad}  {flag}{'' if d.usable else '  (masked)'}", flush=True)
            if changed and self.mute is not None:
                self.mute.set(bool(d.muted))


def run_file(detector: LiveForestDetector, path: Path, chunk: int, report: Reporter) -> None:
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate != SAMPLE_RATE:
        raise SystemExit(f"{path} is {info.samplerate} Hz; the detector needs {SAMPLE_RATE}")
    for block in sf.blocks(str(path), blocksize=chunk, dtype="int16", always_2d=True):
        mono = block.mean(axis=1).astype(np.int16) if block.shape[1] > 1 else block[:, 0]
        t = time.perf_counter()
        decisions = detector.push(mono)
        report.compute_s += time.perf_counter() - t
        report(decisions)


def run_device(detector: LiveForestDetector, device: str, report: Reporter) -> None:
    from ..audio.capture import DISCONTINUITY, PAD, ContinuousCapture
    from ..audio.devices import choose_capture_rate, resolve_device
    from ..audio.resample import Resampler

    dev = resolve_device(int(device) if device.isdigit() else device, prefer_hw=True)
    choice = choose_capture_rate(dev, target=SAMPLE_RATE)
    capture = ContinuousCapture(
        dev.index, choice.rate, choice.channels,
        blocksize=DEFAULT_BLOCKSIZE, queue_blocks=DEFAULT_QUEUE_BLOCKS,
        stall_timeout=DEFAULT_STALL_TIMEOUT, device_name=dev.name,
    )

    def request_stop(signum, _frame):
        log.info("signal %s received; stopping", signal.Signals(signum).name)
        capture.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    log.info("listening on %s at %d Hz%s", dev.name, choice.rate,
             " (resampling to 32 kHz)" if choice.needs_resample else "")
    resampler = Resampler(choice.rate, SAMPLE_RATE)
    capture.start()
    try:
        for block in capture.blocks():
            if block.kind == DISCONTINUITY:
                # A long outage: the trailing windows describe audio from
                # before it, so start over, as offline starts a new run.
                log.warning("capture discontinuity: resetting the detector")
                resampler = Resampler(choice.rate, SAMPLE_RATE)
                detector.reset()
                continue
            samples = resampler.process(block.samples)
            t = time.perf_counter()
            if block.kind == PAD:
                if samples.size:
                    decisions = detector.push(samples, fabricated=True)
                else:
                    detector.note_unmeasured_loss()
                    decisions = []
            else:
                decisions = detector.push(samples)
            report.compute_s += time.perf_counter() - t
            report(decisions)
    finally:
        close = getattr(capture, "close", None)
        if close is not None:
            close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sorinity.live", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bundle", type=Path, default=Path("work/models/bundle-rf.npz"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", help="capture device, as for the recorder")
    source.add_argument("--file", type=Path, help="replay a 32 kHz recording at full speed")
    parser.add_argument("--chunk", type=int, default=4096, help="--file samples per push")
    parser.add_argument("--every", type=int, default=20,
                        help="print every Nth step (and every change); 0 = changes only")
    parser.add_argument("--mute", metavar="TV_HOST", help="mute this webOS TV on detections")
    parser.add_argument("--gru", type=Path, metavar="DIR",
                        help="the mn10 GRU export (gru_manifest.json + ONNX files)")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    try:
        bundle = DetectorBundle.load(args.bundle)
        gru = None
        if args.gru:
            from .gru import GruBranch

            gru = GruBranch.load(args.gru)
            if not bundle.needs_gru:
                log.warning("this bundle does not use the GRU; ignoring --gru")
        detector = LiveForestDetector(bundle, gru=gru)
    except (BundleError, FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 2
    log.info("bundle %s: %d trees, %d features, branches %s, bias %+.2f (held out: %s)",
             args.bundle, bundle.forest.n_trees, len(bundle.feature_names),
             "+".join(bundle.stacker.branches), bundle.bias, bundle.holdout)

    mute = TvMute(args.mute, read_key()) if args.mute else None
    report = Reporter(args.every, mute)
    started = time.perf_counter()
    try:
        if args.file:
            run_file(detector, args.file, args.chunk, report)
        else:
            run_device(detector, args.device, report)
    except KeyboardInterrupt:
        pass
    finally:
        if mute is not None:
            mute.close()

    if report.steps:
        audio_s = report.steps * bundle.spec.step_s
        print(f"\n{report.steps} steps ({audio_s / 60:.1f} min of audio), "
              f"muted {report.muted_steps * bundle.spec.step_s / 60:.1f} min; "
              f"{1000 * report.compute_s / report.steps:.2f} ms per step "
              f"(budget {1000 * bundle.spec.step_s:.0f} ms), "
              f"{audio_s / (time.perf_counter() - started):.0f}x realtime overall")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
