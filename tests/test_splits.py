"""Grouped splitting, and the sentinel that catches a silent leak.

In-sample stacking and channel leakage both produce a *better* number, so
neither announces itself. The sentinel below is the only cheap way to prove the
fold machinery actually withholds the test rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.evaluate.splits import group_kfold, holdout_channel, out_of_fold

CHANNELS = ["Animal Planet", "TSN", "Cartoon Network", "Discovery Channel"]


def _groups(per_channel: int = 50) -> list[str]:
    return [c for c in CHANNELS for _ in range(per_channel)]


def test_holdout_keeps_the_channel_entirely_on_one_side():
    groups = _groups()
    train, test = holdout_channel(groups, "Discovery Channel")
    array = np.asarray(groups)
    assert set(array[test]) == {"Discovery Channel"}
    assert "Discovery Channel" not in set(array[train])
    assert np.intersect1d(train, test).size == 0


def test_holdout_rejects_an_absent_channel():
    with pytest.raises(ValueError, match="no samples on channel"):
        holdout_channel(_groups(), "BBC Four")


def test_no_channel_appears_on_both_sides_of_a_fold():
    groups = _groups()
    array = np.asarray(groups)
    for split in group_kfold(groups):
        assert set(array[split.train]).isdisjoint(set(array[split.test]))
        assert split.train.size and split.test.size


def test_folds_are_deterministic():
    """The stacker is fitted on these folds; they must not drift run to run."""
    first = [s.held_out for s in group_kfold(_groups())]
    second = [s.held_out for s in group_kfold(_groups())]
    assert first == second


def test_unknown_channel_is_never_trained_on_or_scored():
    groups = _groups(10) + [None] * 7
    array = np.asarray(["" if g is None else g for g in groups])
    for split in group_kfold(groups):
        assert "" not in set(array[split.train])
        assert "" not in set(array[split.test])


def test_single_channel_cannot_be_cross_validated():
    with pytest.raises(ValueError, match="need >= 2 channels"):
        group_kfold(["TSN"] * 20)


def test_out_of_fold_does_not_leak_training_rows():
    """The sentinel.

    ``fit_predict`` here memorizes every training row and reports its label if
    it sees that row again. A correct split never shows a training row at test
    time, so every prediction must be the 0.5 "never seen it" sentinel. Any
    0/1 getting through means the row was in both halves -- which is exactly
    the failure that makes an in-sample stacker look good and then disappoint
    on live TV.
    """
    groups = _groups(40)
    x = np.arange(len(groups), dtype=float).reshape(-1, 1)
    y = (x.ravel() % 2).astype(int)

    def memorizing(x_train, y_train, x_test):
        seen = {float(row[0]): int(label) for row, label in zip(x_train, y_train)}
        return np.array([seen.get(float(row[0]), 0.5) for row in x_test])

    oof, splits = out_of_fold(memorizing, x, y, groups)
    assert len(splits) == len(CHANNELS)
    assert np.all(oof == 0.5), "a training row was visible at test time"
    assert not np.isnan(oof).any(), "every named row should get a prediction"


def test_rows_without_a_group_get_nan_not_a_guess():
    groups = ["TSN"] * 10 + ["Animal Planet"] * 10 + [None] * 5
    x = np.arange(25, dtype=float).reshape(-1, 1)
    y = np.zeros(25, dtype=int)
    oof, _ = out_of_fold(lambda a, b, c: np.full(c.shape[0], 0.25), x, y, groups)
    assert np.isnan(oof[-5:]).all(), "ungrouped rows were never held out"
    assert np.isfinite(oof[:20]).all()


def test_shape_mismatch_from_fit_predict_is_an_error():
    groups = _groups(10)
    x = np.arange(len(groups), dtype=float).reshape(-1, 1)
    y = np.zeros(len(groups), dtype=int)
    with pytest.raises(ValueError, match="predictions for"):
        out_of_fold(lambda a, b, c: np.zeros(3), x, y, groups)
