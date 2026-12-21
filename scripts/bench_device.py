#!/usr/bin/env python3
"""On-device benchmark of the live detector: per-step latency, throughput, memory, power.

Replays a 32 kHz recording through ``LiveForestDetector`` one 0.5 s step at a time and
times every step, so the numbers are the ones the live service pays. Run it on the
Jetson with the live service stopped (they would share the GPU, not the capture device):

    # optimized: forest + mn10/GRU on the GPU
    scripts/bench_device.py --bundle work/models/ensemble-b0/bundle-ensemble.npz \\
        --gru work/gru/latest --provider cuda --file some_hour.flac --out bench/ensemble-cuda
    # baseline: the same FP32 graphs on the CPU execution provider
    scripts/bench_device.py --bundle work/models/ensemble-b0/bundle-ensemble.npz \\
        --gru work/gru/latest --provider cpu --file some_hour.flac --out bench/ensemble-cpu
    # baseline: the milestone system, forest alone (a bundle from scripts/train.py)
    scripts/bench_device.py --bundle work/models/bundle-rf.npz \\
        --file some_hour.flac --out bench/forest-only

``--realtime`` paces the replay at one step per 0.5 s, which is the duty cycle the
service runs at; use it for the power numbers. Without it the replay runs flat out and
power is an upper bound. If ``tegrastats`` is on PATH it is started alongside and its
raw log kept, with VDD_IN summarized.

Writes ``<out>.json`` (summary) and ``<out>.csv`` (every step's compute time, the raw log).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.config import SAMPLE_RATE  # noqa: E402
from sorinity.live import DetectorBundle, LiveForestDetector  # noqa: E402

PROVIDERS = {"cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"], "cpu": ["CPUExecutionProvider"]}


def load_gru(directory: Path, provider: str):
    """``GruBranch.load`` with the execution provider chosen here, not by availability."""
    import onnxruntime as ort

    from sorinity.live.gru import MANIFEST, GruBranch

    manifest = json.loads((directory / MANIFEST).read_text())
    available = ort.get_available_providers()
    wanted = [p for p in PROVIDERS[provider] if p in available]
    if provider == "cuda" and "CUDAExecutionProvider" not in wanted:
        raise SystemExit(f"CUDAExecutionProvider is not available here (have {available})")
    sessions = [ort.InferenceSession(str(directory / manifest["files"][role]["name"]), providers=wanted)
                for role in ("trunk", "gru")]
    used = [s.get_providers()[0] for s in sessions]
    return GruBranch(sessions[0], sessions[1], manifest), used, ort.__version__


def percentiles(ms: np.ndarray) -> dict:
    return {"mean_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
            "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)),
            "max_ms": float(ms.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--gru", type=Path, help="GRU export directory; omit for a forest-only bundle")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="cuda")
    ap.add_argument("--file", type=Path, required=True, help="a 32 kHz recording to replay")
    ap.add_argument("--seconds", type=float, default=1800.0, help="audio to replay after warm-up")
    ap.add_argument("--warmup-steps", type=int, default=120, help="steps run but not timed (60 s)")
    ap.add_argument("--realtime", action="store_true", help="pace at one step per 0.5 s (for power)")
    ap.add_argument("--out", type=Path, required=True, help="output prefix: writes .json and .csv")
    args = ap.parse_args()

    import soundfile as sf

    bundle = DetectorBundle.load(args.bundle)
    gru, used, ort_version = (None, [], None)
    if args.gru:
        gru, used, ort_version = load_gru(args.gru, args.provider)
    detector = LiveForestDetector(bundle, gru=gru)
    step = int(round(bundle.spec.step_s * SAMPLE_RATE))
    n_timed = int(args.seconds / bundle.spec.step_s)

    info = sf.info(str(args.file))
    if info.samplerate != SAMPLE_RATE:
        raise SystemExit(f"{args.file} is {info.samplerate} Hz; the detector needs {SAMPLE_RATE}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tegra, tegra_log = None, args.out.with_suffix(".tegrastats.log")
    if shutil.which("tegrastats"):
        tegra = subprocess.Popen(["tegrastats", "--interval", "1000", "--logfile", str(tegra_log)])

    times, muted, i = [], 0, 0
    t_start = t_timed = time.perf_counter()
    try:
        for block in sf.blocks(str(args.file), blocksize=step, dtype="int16", always_2d=True):
            if block.shape[0] < step or i >= args.warmup_steps + n_timed:
                break
            mono = block.mean(axis=1).astype(np.int16) if block.shape[1] > 1 else block[:, 0]
            t = time.perf_counter()
            decisions = detector.push(mono)
            dt = time.perf_counter() - t
            if i == args.warmup_steps:
                t_timed = time.perf_counter() - dt
            if i >= args.warmup_steps:
                times.append(dt)
                muted += sum(d.muted for d in decisions)
            i += 1
            if args.realtime:
                time.sleep(max(0.0, t_start + i * bundle.spec.step_s - time.perf_counter()))
    finally:
        wall = time.perf_counter() - t_timed
        if tegra is not None:
            tegra.terminate()
            tegra.wait(timeout=5)
    if not times:
        raise SystemExit("the recording is shorter than the warm-up")

    ms = 1000 * np.asarray(times)
    audio_s = len(times) * bundle.spec.step_s
    summary = {
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "bundle": str(args.bundle), "branches": list(bundle.stacker.branches),
        "gru": str(args.gru) if args.gru else None, "provider_requested": args.provider if args.gru else None,
        "providers_used": used, "onnxruntime": ort_version, "file": args.file.name,
        "realtime_paced": args.realtime, "warmup_steps": args.warmup_steps, "steps_timed": len(times),
        "audio_s": audio_s, "step_s": bundle.spec.step_s, **percentiles(ms),
        "steps_per_s": float(len(times) / ms.sum() * 1000), "x_realtime": float(audio_s / (ms.sum() / 1000)),
        "wall_s": wall, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "muted_steps": int(muted),
        "size_mb": {"bundle": args.bundle.stat().st_size / 2**20,
                    **({p.name: p.stat().st_size / 2**20 for p in sorted(args.gru.glob("*.onnx"))} if args.gru else {})},
    }
    if tegra is not None and tegra_log.exists():
        # Skip the warm-up seconds (one tegrastats line per second of wall time).
        lines = tegra_log.read_text().splitlines()
        skip = int(t_timed - t_start)
        vdd = [int(m.group(1)) for line in lines[skip:] if (m := re.search(r"VDD_IN (\d+)mW", line))]
        ram = [int(m.group(1)) for line in lines[skip:] if (m := re.search(r"RAM (\d+)/", line))]
        if vdd:
            mean_w = float(np.mean(vdd)) / 1000
            summary["power"] = {"vdd_in_mean_w": mean_w, "vdd_in_max_w": max(vdd) / 1000, "samples": len(vdd),
                                "energy_per_step_j": mean_w * wall / len(times)}
        if ram:
            summary["system_ram_max_mb"] = max(ram)

    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savetxt(args.out.with_suffix(".csv"), ms, fmt="%.4f", header="compute_ms_per_step", comments="")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
