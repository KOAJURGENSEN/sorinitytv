"""Segment in, feature bundle out. Pure numpy, so this runs on the Jetson.

Two things here are easy to get subtly wrong and expensive to notice:

**Block seams.** Blocks are advanced by exactly ``block_steps * step_frames``
and carry ``spec.overlap`` samples forward, so the frame grid tiles the segment
with no frame lost or duplicated at a seam. A mistake here produces features
that are fine offline and misaligned live.

**Segment seams.** Framing an hour from sample 0 yields 7 199 whole steps, not
7 200 -- the last frames run off the end. Left alone, concatenating a
contiguous run would lose half a second at every hour boundary, which matters
precisely because ad breaks straddle those boundaries. So every segment is
framed with ``spec.overlap`` samples of left context: the real tail of the
previous segment when there is one, zeros at the start of a run. Every full
segment then yields exactly 7 200 steps, step ``k`` covers segment-local
``[k * step_s, (k+1) * step_s)``, and runs concatenate sample-exactly.

The zeros at a run's first step are not a quiet fudge: a run start is
non-contiguous by definition, so ``dataset.usable_mask`` has already masked
that step through its continuity guard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from ..dataset.index import Segment, usable_mask
from . import mfcc as mfcc_mod
from .handcrafted import DEFAULT_WINDOWS_S, pool_trailing, short_time
from .stft import FrameSpec, magnitude, mel_filters, window

#: Bump when a change would make cached features incomparable with fresh ones.
FEATURE_VERSION = 1

_EPS = 1e-10


@dataclass(frozen=True)
class ExtractConfig:
    spec: FrameSpec = field(default_factory=FrameSpec)
    n_mels: int = 64
    n_mfcc: int = mfcc_mod.DEFAULT_N_MFCC
    mfcc_subsample: int = mfcc_mod.DEFAULT_SUBSAMPLE
    windows_s: tuple[float, ...] = DEFAULT_WINDOWS_S
    #: Steps per read block. 600 keeps the magnitude array around 60 MB.
    block_steps: int = 600


@dataclass
class SegmentFeatures:
    segment: str
    step_s: float
    feature_version: int
    logmel: np.ndarray          # (T, n_mels) float32, mean-pooled per step
    hand: np.ndarray            # (T, D) float32, trailing statistics
    hand_names: list[str]
    mfcc_sub: np.ndarray        # (T * frames_per_step / subsample, n_mfcc)
    mfcc_subsample: int
    usable: np.ndarray          # (T,) bool, from the recorder's own accounting
    channel: str | None = None
    frame_offset_in_session: int = 0
    session_id: str = ""

    @property
    def n_steps(self) -> int:
        return self.logmel.shape[0]

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            logmel=self.logmel,
            hand=self.hand,
            mfcc_sub=self.mfcc_sub,
            usable=self.usable,
            meta=json.dumps(
                {
                    "segment": self.segment,
                    "step_s": self.step_s,
                    "feature_version": self.feature_version,
                    "hand_names": self.hand_names,
                    "mfcc_subsample": self.mfcc_subsample,
                    "channel": self.channel,
                    "frame_offset_in_session": self.frame_offset_in_session,
                    "session_id": self.session_id,
                }
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "SegmentFeatures":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(
                logmel=data["logmel"],
                hand=data["hand"],
                mfcc_sub=data["mfcc_sub"],
                usable=data["usable"],
                hand_names=list(meta["hand_names"]),
                segment=meta["segment"],
                step_s=meta["step_s"],
                feature_version=meta["feature_version"],
                mfcc_subsample=meta["mfcc_subsample"],
                channel=meta.get("channel"),
                frame_offset_in_session=meta.get("frame_offset_in_session", 0),
                session_id=meta.get("session_id", ""),
            )


def iter_blocks(
    path: Path, spec: FrameSpec, *, block_steps: int, carry: np.ndarray | None = None
) -> Iterator[np.ndarray]:
    """int16 blocks whose frame grids tile the file exactly.

    ``carry`` is the previous *segment's* final ``spec.overlap`` samples, or
    ``None`` to start a run (zeros are substituted).
    """
    tail = (
        np.zeros(spec.overlap, dtype=np.int16)
        if carry is None
        else np.asarray(carry[-spec.overlap :], dtype=np.int16)
    )
    if tail.shape[0] < spec.overlap:
        tail = np.concatenate(
            [np.zeros(spec.overlap - tail.shape[0], dtype=np.int16), tail]
        )

    advance = block_steps * spec.step_frames
    with sf.SoundFile(str(path)) as handle:
        while True:
            chunk = handle.read(advance, dtype="int16", always_2d=False)
            if chunk.shape[0] == 0:
                return
            block = np.concatenate([tail, chunk])
            yield block
            if chunk.shape[0] < advance:
                return
            tail = block[-spec.overlap :]


def segment_tail(path: Path, spec: FrameSpec) -> np.ndarray:
    """The last ``spec.overlap`` samples, to carry into the next segment."""
    info = sf.info(str(path))
    start = max(info.frames - spec.overlap, 0)
    with sf.SoundFile(str(path)) as handle:
        handle.seek(start)
        return handle.read(spec.overlap, dtype="int16", always_2d=False)


def extract_segment(
    seg: Segment, cfg: ExtractConfig | None = None, *, carry: np.ndarray | None = None
) -> SegmentFeatures:
    """One pass over the audio, feeding mel, handcrafted and MFCC together."""
    cfg = cfg or ExtractConfig()
    spec = cfg.spec
    win = window(spec)
    filters = mel_filters(spec, n_mels=cfg.n_mels)
    dct = mfcc_mod.dct_matrix(cfg.n_mels, cfg.n_mfcc)

    logmel_steps: list[np.ndarray] = []
    per_frame_parts: list[np.ndarray] = []
    mfcc_parts: list[np.ndarray] = []
    names: tuple[str, ...] = ()

    for block in iter_blocks(seg.audio, spec, block_steps=cfg.block_steps, carry=carry):
        mag = magnitude(block, spec, win)
        whole = (mag.shape[0] // spec.frames_per_step) * spec.frames_per_step
        if whole == 0:
            continue
        mag = mag[:whole]

        logmel_frames = np.log(mag.astype(np.float32) ** 2 @ filters.T + _EPS)
        logmel_steps.append(
            logmel_frames.reshape(-1, spec.frames_per_step, cfg.n_mels).mean(axis=1)
        )
        mfcc_parts.append((logmel_frames[:: cfg.mfcc_subsample] @ dct.T).astype(np.float32))

        features, names = short_time(block, mag, spec)
        per_frame_parts.append(features)

    if not logmel_steps:
        empty_hand, labels = pool_trailing(
            np.zeros((0, 7), dtype=np.float32), spec=spec, n_steps=0, windows_s=cfg.windows_s
        )
        return SegmentFeatures(
            segment=seg.stem,
            step_s=spec.step_s,
            feature_version=FEATURE_VERSION,
            logmel=np.zeros((0, cfg.n_mels), dtype=np.float32),
            hand=empty_hand,
            hand_names=labels,
            mfcc_sub=np.zeros((0, cfg.n_mfcc), dtype=np.float32),
            mfcc_subsample=cfg.mfcc_subsample,
            usable=np.zeros(0, dtype=bool),
            channel=seg.channel,
            frame_offset_in_session=seg.frame_offset_in_session,
            session_id=seg.session_id,
        )

    logmel = np.concatenate(logmel_steps, axis=0)
    per_frame = np.concatenate(per_frame_parts, axis=0)
    n_steps = logmel.shape[0]
    hand, labels = pool_trailing(
        per_frame, spec=spec, n_steps=n_steps, windows_s=cfg.windows_s, names=names
    )

    usable = usable_mask(seg, step_frames=spec.step_frames)[:n_steps]
    if usable.shape[0] < n_steps:  # carry made us one step longer than the raw file
        usable = np.concatenate([usable, np.ones(n_steps - usable.shape[0], dtype=bool)])

    return SegmentFeatures(
        segment=seg.stem,
        step_s=spec.step_s,
        feature_version=FEATURE_VERSION,
        logmel=logmel,
        hand=hand,
        hand_names=labels,
        mfcc_sub=np.concatenate(mfcc_parts, axis=0),
        mfcc_subsample=cfg.mfcc_subsample,
        usable=usable,
        channel=seg.channel,
        frame_offset_in_session=seg.frame_offset_in_session,
        session_id=seg.session_id,
    )


def extract_run(
    segments: Sequence[Segment], cfg: ExtractConfig | None = None
) -> Iterator[SegmentFeatures]:
    """Extract a contiguous run, carrying the seam between segments."""
    cfg = cfg or ExtractConfig()
    carry: np.ndarray | None = None
    for seg in segments:
        yield extract_segment(seg, cfg, carry=carry)
        carry = segment_tail(seg.audio, cfg.spec)


def _extract_one_run(job: tuple[list[Segment], ExtractConfig, Path, bool]) -> list[Path]:
    segments, cfg, out_dir, skip_existing = job
    # A run is extracted as a unit even when some members are cached, because a
    # segment's framing depends on its predecessor's tail; only the write is
    # skipped. Runs where *everything* is cached are dropped before we get here.
    written: list[Path] = []
    for features in extract_run(segments, cfg):
        path = Path(out_dir) / f"{features.segment}.npz"
        if skip_existing and path.exists():
            continue
        features.save(path)
        written.append(path)
    return written


def extract_directory(
    directory: Path,
    out_dir: Path,
    cfg: ExtractConfig | None = None,
    *,
    history: Path | None = None,
    groups: Mapping[str, str] | None = None,
    jobs: int = 1,
    skip_existing: bool = False,
) -> list[Path]:
    """Extract every finished segment, parallel across runs.

    Parallelism is per *run*, not per segment, because a segment's framing
    depends on its predecessor's tail. Within a run extraction stays sequential;
    across runs it is embarrassingly parallel.

    ``groups`` (``{stem: group}``, e.g. genre from ``training_data/labels/``)
    sets each segment's grouping key directly and wins over ``history``.
    Segments it does not name keep whatever ``history`` gave them.
    """
    from ..dataset.index import load_segments, resolve_channels, runs as split_runs

    cfg = cfg or ExtractConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = load_segments(directory)
    if history is not None:
        segments = resolve_channels(segments, history=history)
    if groups is not None:
        for seg in segments:
            seg.channel = groups.get(seg.stem, seg.channel)

    jobs_list = []
    for run in split_runs(segments):
        if skip_existing and all(
            (out_dir / f"{s.stem}.npz").exists() for s in run.segments
        ):
            continue
        jobs_list.append((run.segments, cfg, out_dir, skip_existing))
    if not jobs_list:
        print("everything already extracted")
        return []

    if jobs <= 1 or len(jobs_list) == 1:
        return [p for job in jobs_list for p in _extract_one_run(job)]

    import multiprocessing as mp

    with mp.Pool(min(jobs, len(jobs_list))) as pool:
        return [p for batch in pool.map(_extract_one_run, jobs_list) for p in batch]
