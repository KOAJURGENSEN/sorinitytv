"""Load ``bundle-rf.npz``: everything the live detector needs, nothing else.

Refuses rather than guesses. A bundle trained with a bag-of-words block but
saved without its codebook (every bundle before ``bundle_version`` 2) cannot
compute 192 of the forest's inputs; running it anyway would feed the forest
zeros and produce confident nonsense.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..features.extract import FEATURE_VERSION, SegmentFeatures
from ..features.stft import FrameSpec
from ..models.forest import DEFAULT_BOAW_WINDOW_STEPS, ForestBundle
from ..models.fuse import DurationPrior, Hysteresis, Stacker


BUNDLE_VERSION = 2


def save_bundle(
    path: Path,
    *,
    forest: ForestBundle,
    codebook: np.ndarray | None,
    stacker: Stacker,
    bias: float,
    prior: DurationPrior,
    hysteresis: Hysteresis,
    sample: SegmentFeatures,
    holdout: str | None = None,
    boaw_window_steps: int = DEFAULT_BOAW_WINDOW_STEPS,
    gru_run_id: str | None = None,
) -> None:
    """Write everything :meth:`DetectorBundle.load` needs.

    Extractor settings are read off ``sample`` (a training segment's
    features) rather than assumed, so the live extractor reproduces what the
    forest was actually trained on.
    """
    spec = FrameSpec(step_s=sample.step_s)
    extra = {} if codebook is None else {"codebook": np.asarray(codebook, dtype=np.float32)}
    np.savez_compressed(
        path,
        **forest.to_npz(),
        **extra,
        meta=json.dumps(
            {
                "bundle_version": BUNDLE_VERSION,
                "feature_names": list(forest.feature_names),
                "stacker": stacker.to_dict(),
                "bias": float(bias),
                "step_s": sample.step_s,
                "holdout": holdout,
                "prior": prior.__dict__,
                "hysteresis": hysteresis.__dict__,
                "codebook_size": 0 if codebook is None else int(codebook.shape[0]),
                "feature_version": FEATURE_VERSION,
                "hand_names": list(sample.hand_names),
                "boaw_window_steps": int(boaw_window_steps),
                "mfcc_subsample": int(sample.mfcc_subsample),
                "n_mfcc": int(sample.mfcc_sub.shape[1]),
                "n_mels": int(sample.logmel.shape[1]),
                "frame_spec": {
                    "sample_rate": spec.sample_rate, "n_fft": spec.n_fft,
                    "hop": spec.hop, "step_s": spec.step_s,
                },
                "decoder": "causal",
                # The GRU export the stacker was fitted against; the live GRU
                # must be the same run or its outputs mean something else.
                "gru_run_id": gru_run_id,
            }
        ),
    )


class BundleError(ValueError):
    """The bundle cannot drive the live detector."""


def rebundle(
    src: Path,
    dst: Path,
    *,
    stacker: Stacker,
    bias: float,
    gru_run_id: str | None,
    expect_sha256: str | None = None,
    extra_meta: dict | None = None,
) -> None:
    """Copy a forest bundle with a new stacker and operating point.

    ``scripts/ensemble.py`` uses this: the forest, codebook and extractor
    settings stay byte-for-byte what ``train.py`` wrote; only the combination
    on top changes. ``expect_sha256`` is the forest bundle the out-of-fold
    predictions were written beside, so they cannot be paired with another.
    """
    import hashlib

    raw = Path(src).read_bytes()
    if expect_sha256 is not None and hashlib.sha256(raw).hexdigest() != expect_sha256:
        raise BundleError(f"{src} is not the forest these out-of-fold predictions came from; "
                          "use the bundle-rf.npz from the same training run")
    if "gru" in stacker.branches and not gru_run_id:
        raise BundleError("a stacker with a GRU branch needs the GRU's run id")
    with np.load(src, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != "meta"}
        meta = json.loads(str(data["meta"]))
    if meta.get("bundle_version", 1) < BUNDLE_VERSION:
        raise BundleError(f"{src} predates live support; retrain the forest first")
    meta.update(stacker=stacker.to_dict(), bias=float(bias), gru_run_id=gru_run_id,
                **(extra_meta or {}))
    np.savez_compressed(dst, **arrays, meta=json.dumps(meta))


@dataclass
class DetectorBundle:
    forest: ForestBundle
    feature_names: list[str]
    hand_names: list[str]
    codebook: np.ndarray | None
    boaw_window_steps: int
    stacker: Stacker
    bias: float
    prior: DurationPrior
    hysteresis: Hysteresis
    spec: FrameSpec
    n_mels: int
    n_mfcc: int
    mfcc_subsample: int
    holdout: str | None = None
    gru_run_id: str | None = None

    @property
    def needs_gru(self) -> bool:
        return "gru" in self.stacker.branches

    @classmethod
    def load(cls, path: Path) -> "DetectorBundle":
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("bundle_version", 1) < BUNDLE_VERSION:
                raise BundleError(
                    f"{path} predates live support (no codebook or extractor settings); "
                    "retrain with the current scripts/train.py"
                )
            if meta["feature_version"] != FEATURE_VERSION:
                raise BundleError(
                    f"{path} was trained on feature_version {meta['feature_version']}, "
                    f"this code extracts {FEATURE_VERSION}"
                )
            if meta.get("decoder") != "causal":
                raise BundleError(f"{path}: operating point was not tuned with the causal decoder")
            if "gru" in meta["stacker"]["branches"] and not meta.get("gru_run_id"):
                raise BundleError(f"{path}: stacks a GRU but does not say which GRU run")
            codebook = data["codebook"] if "codebook" in data.files else None
            if meta["codebook_size"] > 0 and codebook is None:
                raise BundleError(f"{path}: trained with a {meta['codebook_size']}-word codebook "
                                  "but the codebook is missing")
            forest = ForestBundle.from_npz(data, list(meta["feature_names"]))

        fs = meta["frame_spec"]
        return cls(
            forest=forest,
            feature_names=list(meta["feature_names"]),
            hand_names=list(meta["hand_names"]),
            codebook=None if codebook is None else np.asarray(codebook, dtype=np.float32),
            boaw_window_steps=int(meta["boaw_window_steps"]),
            stacker=Stacker.from_dict(meta["stacker"]),
            bias=float(meta["bias"]),
            prior=DurationPrior(**meta["prior"]),
            hysteresis=Hysteresis(**meta["hysteresis"]),
            spec=FrameSpec(sample_rate=fs["sample_rate"], n_fft=fs["n_fft"],
                           hop=fs["hop"], step_s=fs["step_s"]),
            n_mels=int(meta["n_mels"]),
            n_mfcc=int(meta["n_mfcc"]),
            mfcc_subsample=int(meta["mfcc_subsample"]),
            holdout=meta.get("holdout"),
            gru_run_id=meta.get("gru_run_id"),
        )
