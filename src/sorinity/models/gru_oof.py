"""The GRU's out-of-fold predictions, as a second branch for the stacker.

``notebooks/sorinity_mn10_gru.ipynb`` (section 10) trains one GRU per genre on
every *other* genre and scores the held-out one, then saves those per-step
probabilities as ``gru_oof.npz``. That is exactly what the stacker needs: a
prediction for every hour from a model that never trained on that hour's genre,
the same grouping ``train.py``'s forest folds use.

**The grids already agree.** GRU step ``i`` is the 2 s window ending at
``(i + 1) * 0.5`` s; forest step ``k`` covers ``[k * 0.5, (k + 1) * 0.5)``. Same
index, so alignment is by position. The two can differ by one step on a short
final segment (they round a partial step differently); anything more means a
different grid or a different file, and is refused.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The only length difference that is rounding rather than a mismatch.
MAX_STEP_SLACK = 1


class GruOofError(ValueError):
    """The GRU predictions cannot be combined with these features."""


@dataclass
class GruOof:
    predictions: dict[str, np.ndarray]     # stem -> (n_steps,) P(ad)
    meta: dict

    @property
    def run_id(self) -> str:
        return str(self.meta.get("run_id", ""))

    @classmethod
    def load(cls, path: Path, *, step_s: float | None = None) -> "GruOof":
        with np.load(path, allow_pickle=False) as data:
            if "meta" not in data.files:
                raise GruOofError(f"{path}: no meta; export it with the current notebook")
            meta = json.loads(str(data["meta"]))
            predictions = {
                k: np.asarray(data[k], dtype=np.float64) for k in data.files if k != "meta"
            }
        if meta.get("fold_by") != "genre":
            raise GruOofError(f"{path}: folds are {meta.get('fold_by')!r}, not 'genre'; "
                              "they would not match the forest's folds")
        if not meta.get("run_id"):
            raise GruOofError(f"{path}: no run_id, so the live GRU could not be matched to it")
        if step_s is not None and abs(float(meta.get("hop_s", -1)) - step_s) > 1e-9:
            raise GruOofError(f"{path}: GRU hop {meta.get('hop_s')} s, features step {step_s} s")
        return cls(predictions, meta)

    def aligned(self, stem: str, n_steps: int) -> np.ndarray | None:
        """``(n_steps,)`` on the forest grid, NaN where the GRU has no step.

        ``None`` when this segment has no GRU prediction at all.
        """
        p = self.predictions.get(stem)
        if p is None:
            return None
        if abs(p.shape[0] - n_steps) > MAX_STEP_SLACK:
            raise GruOofError(
                f"{stem}: GRU has {p.shape[0]} steps, features have {n_steps}; "
                "not the same grid or not the same audio"
            )
        out = np.full(n_steps, np.nan)
        m = min(n_steps, p.shape[0])
        out[:m] = p[:m]
        return out
