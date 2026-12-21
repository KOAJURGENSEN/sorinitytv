"""Stack the forest and the mn10 GRU: a logistic regression over their logits.

The third training stage, after the two models are trained on their own:

* ``scripts/train.py`` writes ``oof-rf.npz``: the forest's probability for every
  step of every hour, from a forest that never trained on that hour's genre
  (role ``oof``), plus the final forest's on the held-out genre (role ``held``).
* The mn10 notebook writes ``gru_oof.npz``: the same for the GRU, with the same
  leave-one-genre-out folds.

:func:`fit_ensemble` fits :func:`~sorinity.models.fuse.fit_stacker` on the
``oof`` rows (both inputs out-of-fold, so neither model looks better than it
is), then tunes the mute bias with the causal decoder exactly as ``train.py``
does for the forest alone. ``scripts/ensemble.py`` writes the result into a copy
of the forest bundle (:func:`sorinity.live.bundle.rebundle`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .evaluate.metrics import frame_metrics
from .evaluate.operating_point import (
    FALSE_MUTE_BUDGET_S_PER_HOUR,
    apply_decoder,
    choose_operating_point,
    report,
)
from .models.fuse import DurationPrior, Hysteresis, Stacker, apply_bias, decide, fit_stacker
from .models.gru_oof import GruOof

ROLES = ("oof", "held")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class EnsembleError(ValueError):
    """The inputs cannot be stacked together."""


@dataclass
class OofSegment:
    stem: str
    genre: str
    role: str               # "oof" or "held"
    p: np.ndarray           # forest P(ad) per step
    y: np.ndarray
    mask: np.ndarray

    @property
    def n(self) -> int:
        return int(self.y.shape[0])


@dataclass
class ForestOof:
    """``oof-rf.npz``: the forest's side of the ensemble's training data."""

    segments: list[OofSegment]
    meta: dict = field(default_factory=dict)

    @property
    def step_s(self) -> float:
        return float(self.meta["step_s"])

    @property
    def holdout(self) -> str | None:
        return self.meta.get("holdout")

    @property
    def prior(self) -> DurationPrior:
        return DurationPrior(**self.meta["prior"])

    @property
    def hysteresis(self) -> Hysteresis:
        return Hysteresis(**self.meta["hysteresis"])

    def save(self, path: Path) -> None:
        index = [{"stem": s.stem, "genre": s.genre, "role": s.role, "n": s.n} for s in self.segments]
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
        np.savez_compressed(
            path,
            meta=json.dumps({**self.meta, "segments": index}),
            p=cat([s.p for s in self.segments], np.float32),
            y=cat([s.y for s in self.segments], np.int8),
            mask=cat([s.mask for s in self.segments], bool),
        )

    @classmethod
    def load(cls, path: Path) -> "ForestOof":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            p, y, mask = (np.asarray(data[k]) for k in ("p", "y", "mask"))
        index = meta.pop("segments")
        if sum(s["n"] for s in index) != p.shape[0]:
            raise EnsembleError(f"{path}: segment index does not cover the arrays")
        out, at = [], 0
        for s in index:
            sl = slice(at, at + s["n"])
            if s["role"] not in ROLES:
                raise EnsembleError(f"{path}: unknown role {s['role']!r}")
            out.append(OofSegment(s["stem"], s["genre"], s["role"],
                                  p[sl].astype(np.float64), y[sl].astype(np.int8), mask[sl].astype(bool)))
            at += s["n"]
        return cls(out, meta)


@dataclass
class Rows:
    """One role's rows, both branches on one grid."""

    inputs: dict[str, np.ndarray]     # {"rf": ..., "gru": ...}
    y: np.ndarray
    mask: np.ndarray
    stems: list[str]
    dropped: list[str]                # stems the GRU had no prediction for

    def __len__(self) -> int:
        return int(self.y.shape[0])


def combine(forest: ForestOof, gru: GruOof, role: str) -> Rows:
    """Pair the two branches step for step; drop hours the GRU never scored.

    A step the GRU lacks (one-step rounding at a short final segment) is masked,
    and its NaN replaced by a neutral 0.5 so nothing downstream sees a NaN.
    """
    p_rf, p_gru, ys, masks, stems, dropped = [], [], [], [], [], []
    for s in forest.segments:
        if s.role != role:
            continue
        g = gru.aligned(s.stem, s.n)
        if g is None:
            dropped.append(s.stem)
            continue
        p_rf.append(s.p)
        p_gru.append(np.nan_to_num(g, nan=0.5))
        ys.append(s.y)
        masks.append(s.mask & np.isfinite(g))
        stems.append(s.stem)
    if not stems:
        z = np.zeros(0)
        return Rows({"rf": z, "gru": z}, z.astype(np.int8), z.astype(bool), [], dropped)
    return Rows({"rf": np.concatenate(p_rf), "gru": np.concatenate(p_gru)},
                np.concatenate(ys), np.concatenate(masks), stems, dropped)


@dataclass
class EnsembleResult:
    stacker: Stacker
    bias: float
    false_mute_s_per_h: float
    ad_recall: float
    curve: list[tuple[float, float, float]]
    pr_auc_alone: dict[str, float]
    pr_auc_combined: float
    oof_table: dict
    held_table: dict | None
    oof_rows: Rows
    held_rows: Rows

    @property
    def budget_met(self) -> bool:
        return self.false_mute_s_per_h <= self.budget_s

    budget_s: float = FALSE_MUTE_BUDGET_S_PER_HOUR
    prior: DurationPrior | None = None   # what the bias was tuned with: the live bundle's prior


def fit_ensemble(
    forest: ForestOof,
    gru: GruOof,
    *,
    budget_s: float | None = None,
    prior: DurationPrior | None = None,
) -> EnsembleResult:
    """Fit the stacker on out-of-fold rows, tune its bias, score held-out rows.

    ``prior`` replaces the forest run's measured duration prior for decoding. The
    stacker never sees it (it fits per-step probabilities), so a new prior needs
    no retraining, only this re-tuning of the bias, and the bundle must then carry
    the same prior or live decoding will not match the bias it was tuned with.
    """
    if abs(float(gru.meta.get("hop_s", forest.step_s)) - forest.step_s) > 1e-9:
        raise EnsembleError(f"GRU hop {gru.meta.get('hop_s')} s, forest step {forest.step_s} s")
    budget = float(forest.meta.get("budget_s", FALSE_MUTE_BUDGET_S_PER_HOUR) if budget_s is None else budget_s)
    oof = combine(forest, gru, "oof")
    held = combine(forest, gru, "held")
    if not oof.mask.any():
        raise EnsembleError("no out-of-fold step has both a forest and a GRU prediction")

    stacker = fit_stacker(oof.inputs, oof.y, mask=oof.mask)
    p_oof = stacker.predict_proba(oof.inputs)
    alone = {}
    for name in ("rf", "gru"):
        one = fit_stacker({name: oof.inputs[name]}, oof.y, mask=oof.mask)
        alone[name] = frame_metrics(oof.y, one.predict_proba({name: oof.inputs[name]}),
                                    mask=oof.mask, threshold=0.5).pr_auc
    combined = frame_metrics(oof.y, p_oof, mask=oof.mask, threshold=0.5).pr_auc

    prior = forest.prior if prior is None else prior
    if abs(prior.step_s - forest.step_s) > 1e-9:
        raise EnsembleError(f"prior step {prior.step_s} s, forest step {forest.step_s} s")
    hysteresis, step_s = forest.hysteresis, forest.step_s
    bias, cost, recall, curve = choose_operating_point(
        oof.y, p_oof, oof.mask, step_s=step_s, prior=prior, hysteresis=hysteresis, budget_s=budget)
    decoded = decide(apply_decoder(apply_bias(p_oof, bias), oof.mask, prior), hysteresis)
    oof_table = report("OUT-OF-FOLD (training genres), forest + GRU", oof.y, p_oof, decoded,
                       oof.mask, step_s=step_s, threshold=0.5)
    held_table = None
    if len(held):
        p_held = stacker.predict_proba(held.inputs)
        decoded = decide(apply_decoder(apply_bias(p_held, bias), held.mask, prior), hysteresis)
        held_table = report(f"HELD-OUT GENRE ({forest.holdout}), forest + GRU", held.y, p_held,
                            decoded, held.mask, step_s=step_s, threshold=0.5)
    return EnsembleResult(stacker, bias, cost, recall, curve, alone, combined, oof_table,
                          held_table, oof, held, budget_s=budget, prior=prior)
