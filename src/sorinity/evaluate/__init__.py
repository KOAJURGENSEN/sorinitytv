"""Splitting and scoring. The barrier between a number and a *wrong* number."""

from __future__ import annotations

from .splits import GroupSplit, group_kfold, holdout_channel, out_of_fold

__all__ = ["GroupSplit", "group_kfold", "holdout_channel", "out_of_fold"]
