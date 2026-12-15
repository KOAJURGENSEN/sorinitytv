"""Forest inference in plain numpy, so the Jetson needs no sklearn.

Two walks, same answer:

* **Many samples** (offline): vectorized over samples, iterating trees and
  depth -- twenty vector operations per tree.
* **A few samples** (live, one row every 0.5 s): vectorized over *trees* too,
  so every (sample, tree) pair descends together and the cost is ~depth vector
  operations in total instead of a Python loop over 300 trees.
"""

from __future__ import annotations

import numpy as np

from .forest import ForestBundle

#: Above this many (sample, tree) pairs the per-tree walk is used instead, to
#: keep the index arrays small.
_JOINT_LIMIT = 2_000_000


def predict_proba(bundle: ForestBundle, x: np.ndarray) -> np.ndarray:
    """``(n_samples,)`` P(ad), averaged over trees."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n * bundle.n_trees <= _JOINT_LIMIT:
        return _predict_joint(bundle, x)
    return _predict_per_tree(bundle, x)


def _predict_joint(bundle: ForestBundle, x: np.ndarray) -> np.ndarray:
    n, n_trees = x.shape[0], bundle.n_trees
    base = bundle.tree_start[:-1].astype(np.int64)            # (T,)
    node = np.broadcast_to(base, (n, n_trees)).copy()         # global node index
    tree_base = np.broadcast_to(base, (n, n_trees))
    rows = np.broadcast_to(np.arange(n)[:, None], (n, n_trees))
    feature = bundle.feature
    while True:
        f = feature[node]
        active = f >= 0
        if not active.any():
            break
        cur = node[active]
        go_left = x[rows[active], f[active]] <= bundle.threshold[cur]
        child = np.where(go_left, bundle.children_left[cur], bundle.children_right[cur])
        node[active] = child + tree_base[active]               # children are tree-local
    return bundle.value[node].mean(axis=1)


def _predict_per_tree(bundle: ForestBundle, x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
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
