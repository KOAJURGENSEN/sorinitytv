"""Channel-grouped splitting, and out-of-fold prediction for the stacker.

Two leaks this module exists to make hard:

**Channel identity.** With only three or four labelled channels, a model that
cannot see the channel label will happily learn it anyway -- from a show's music
bed, a station's loudness profile, its codec chain. Scoring on a channel that
appeared in training measures memorization. So the only evaluation entry point
is :func:`holdout_channel`, and every fold is grouped by channel.

**In-sample stacking.** A logistic layer trained on its base models' *training*
predictions sees probabilities that are overconfident in a way they will never
be at inference, and weights them accordingly. :func:`out_of_fold` takes a
``fit_predict`` *callable* rather than fitted models, which forces every
per-fold decision -- the scaler, and critically the bag-of-words codebook --
to be made on training groups only. Fitting a codebook across all channels is
transductive leakage and is the subtlest mistake available here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np


@dataclass
class GroupSplit:
    fold: int
    train: np.ndarray    # integer indices
    test: np.ndarray
    held_out: tuple[str, ...]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"GroupSplit(fold={self.fold}, n_train={self.train.size}, "
            f"n_test={self.test.size}, held_out={self.held_out})"
        )


def _as_array(groups: Iterable[str | None]) -> np.ndarray:
    return np.asarray(["" if g is None else str(g) for g in groups], dtype=object)


def holdout_channel(
    groups: Iterable[str | None], channel: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(train_idx, test_idx)`` with ``channel`` entirely on the test side."""
    array = _as_array(groups)
    test = np.flatnonzero(array == channel)
    if test.size == 0:
        raise ValueError(
            f"no samples on channel {channel!r}; have {sorted(set(array)) }"
        )
    train = np.flatnonzero((array != channel) & (array != ""))
    if train.size == 0:
        raise ValueError(f"holding out {channel!r} leaves nothing to train on")
    return train, test


def group_kfold(groups: Iterable[str | None], n_splits: int | None = None) -> list[GroupSplit]:
    """Folds that never put a channel on both sides.

    Channels are dealt to folds largest-first, so folds stay balanced in sample
    count without randomness -- the same data always produces the same folds,
    which matters when the stacker is fitted on the result.
    """
    array = _as_array(groups)
    named = np.flatnonzero(array != "")
    channels = sorted(set(array[named]))
    if not channels:
        raise ValueError("no named channels; cannot build a grouped split")

    n_splits = min(n_splits or len(channels), len(channels))
    if n_splits < 2:
        raise ValueError(f"need >= 2 channels to cross-validate, have {len(channels)}")

    counts = {c: int((array == c).sum()) for c in channels}
    buckets: list[list[str]] = [[] for _ in range(n_splits)]
    loads = [0] * n_splits
    for channel in sorted(channels, key=lambda c: -counts[c]):
        target = int(np.argmin(loads))
        buckets[target].append(channel)
        loads[target] += counts[channel]

    splits: list[GroupSplit] = []
    for fold, held in enumerate(buckets):
        mask = np.isin(array, held)
        splits.append(
            GroupSplit(
                fold=fold,
                train=np.flatnonzero(~mask & (array != "")),
                test=np.flatnonzero(mask),
                held_out=tuple(sorted(held)),
            )
        )
    return splits


def out_of_fold(
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str | None],
    *,
    n_splits: int | None = None,
    splits: list[GroupSplit] | None = None,
) -> tuple[np.ndarray, list[GroupSplit]]:
    """Out-of-fold predictions over channel-grouped folds.

    ``fit_predict(x_train, y_train, x_test) -> p_test`` is called once per fold.
    Everything fitted on data -- scalers, codebooks, the model -- must happen
    *inside* that callable, which is the whole point of taking a callable.

    Samples whose group is unknown get ``nan``: they were never held out, so
    there is no honest out-of-fold prediction for them.
    """
    splits = splits if splits is not None else group_kfold(groups, n_splits)
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    for split in splits:
        if split.train.size == 0 or split.test.size == 0:
            continue
        predicted = np.asarray(
            fit_predict(x[split.train], y[split.train], x[split.test]), dtype=np.float64
        )
        if predicted.shape[0] != split.test.size:
            raise ValueError(
                f"fold {split.fold}: fit_predict returned {predicted.shape[0]} "
                f"predictions for {split.test.size} test rows"
            )
        out[split.test] = predicted
    return out, splits
