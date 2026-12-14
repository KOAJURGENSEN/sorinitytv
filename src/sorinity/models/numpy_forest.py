"""Forest inference in plain numpy, so the Jetson needs no sklearn.

The tree walk is vectorized over *samples*, iterating only over depth: at each
level every still-active sample takes one branch. Depth is ~20, so this is
twenty vector operations per tree rather than a Python loop per sample.
"""

from __future__ import annotations

import numpy as np

from .forest import ForestBundle


def predict_proba(bundle: ForestBundle, x: np.ndarray) -> np.ndarray:
    """``(n_samples,)`` P(ad), averaged over trees."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    total = np.zeros(n, dtype=np.float64)
    for tree in range(bundle.n_trees):
        base = int(bundle.tree_start[tree])
        end = int(bundle.tree_start[tree + 1])
        left = bundle.children_left[base:end]
        right = bundle.children_right[base:end]
        feature = bundle.feature[base:end]
        threshold = bundle.threshold[base:end]

        node = np.zeros(n, dtype=np.int32)
        active = feature[node] >= 0
        while active.any():
            current = node[active]
            go_left = x[active, feature[current]] <= threshold[current]
            node[active] = np.where(go_left, left[current], right[current])
            active = feature[node] >= 0
        total += bundle.value[base:end][node]

    return total / bundle.n_trees
