"""The handcrafted-feature branch: a random forest over Valadao-style features.

A forest earns its place here for reasons beyond accuracy. It needs no feature
scaling, tolerates the wildly different units in the handcrafted block (dBFS
next to hertz next to a normalized histogram), trains in seconds on a laptop
CPU, and reports feature importances -- which is the difference between a
progress report that says "0.9 F1" and one that says *why*.

sklearn is imported lazily inside :func:`fit_forest`, following the
``devices._sd()`` convention: the live path must stay numpy-only, and the test
suite must keep passing on a machine with neither sklearn nor torch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..features import mfcc as mfcc_mod
from ..features.extract import SegmentFeatures

#: Trailing window for the bag-of-words histogram, in steps (40 * 0.5 s = 20 s).
DEFAULT_BOAW_WINDOW_STEPS = 40


@dataclass
class ForestBundle:
    """A fitted forest flattened into arrays, for numpy-only inference.

    sklearn's own pickle is version-fragile and would drag sklearn onto the
    Jetson. Flat arrays are both portable and trivially verifiable -- there is
    a test asserting this reproduces sklearn's ``predict_proba`` to 1e-6.
    """

    children_left: np.ndarray     # (n_nodes,) int32, -1 at a leaf
    children_right: np.ndarray
    feature: np.ndarray           # (n_nodes,) int32, -1 at a leaf
    threshold: np.ndarray         # (n_nodes,) float64
    value: np.ndarray             # (n_nodes,) float64, P(ad) at a leaf
    tree_start: np.ndarray        # (n_trees + 1,) int32 offsets into the above
    feature_names: list[str]

    @property
    def n_trees(self) -> int:
        return self.tree_start.shape[0] - 1

    def to_npz(self) -> dict[str, np.ndarray]:
        return {
            "forest_children_left": self.children_left,
            "forest_children_right": self.children_right,
            "forest_feature": self.feature,
            "forest_threshold": self.threshold,
            "forest_value": self.value,
            "forest_tree_start": self.tree_start,
        }

    @classmethod
    def from_npz(cls, data, feature_names: list[str]) -> "ForestBundle":
        return cls(
            children_left=data["forest_children_left"],
            children_right=data["forest_children_right"],
            feature=data["forest_feature"],
            threshold=data["forest_threshold"],
            value=data["forest_value"],
            tree_start=data["forest_tree_start"],
            feature_names=feature_names,
        )


def rf_matrix(
    features: SegmentFeatures,
    codebook: np.ndarray | None = None,
    *,
    boaw_window_steps: int = DEFAULT_BOAW_WINDOW_STEPS,
) -> tuple[np.ndarray, list[str]]:
    """``(n_steps, D)`` design matrix for the forest branch.

    The handcrafted block, optionally followed by the bag-of-audio-words
    histogram. ``codebook`` must have been fitted on *training* segments only;
    fitting it across every channel leaks the held-out channel's timbre into
    the model and is the least visible mistake available here.
    """
    blocks = [features.hand]
    names = list(features.hand_names)

    if codebook is not None and codebook.shape[0] > 0:
        histogram = mfcc_mod.histogram(
            features.mfcc_sub,
            codebook,
            n_steps=features.n_steps,
            frames_per_step=50 / features.mfcc_subsample,
            window_steps=boaw_window_steps,
        )
        blocks.append(histogram)
        names += [f"boaw_{i:03d}" for i in range(codebook.shape[0])]

    return np.concatenate(blocks, axis=1).astype(np.float32), names


def fit_forest(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    n_estimators: int = 300,
    min_samples_leaf: int = 20,
    max_features: str | float = "sqrt",
    seed: int = 0,
    n_jobs: int = -1,
):
    """Fit a forest. Returns the sklearn estimator (training-side only).

    ``min_samples_leaf`` is deliberately large. Consecutive steps are strongly
    correlated, so the *effective* sample size is the number of independent ad
    breaks -- a few dozen -- not the tens of thousands of rows. A forest grown
    to pure leaves on correlated rows memorizes the specific breaks it saw.

    ``class_weight="balanced_subsample"`` because ads are a minority class and
    recall on them is what the product needs.
    """
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=n_jobs,
    )
    model.fit(x, y)
    model._sorinity_feature_names = list(feature_names or [])
    return model


def export_forest(model, feature_names: list[str] | None = None) -> ForestBundle:
    """Flatten a fitted forest into the arrays numpy inference walks."""
    lefts, rights, feats, thresholds, values, starts = [], [], [], [], [], [0]
    for estimator in model.estimators_:
        tree = estimator.tree_
        lefts.append(tree.children_left.astype(np.int32))
        rights.append(tree.children_right.astype(np.int32))
        feats.append(tree.feature.astype(np.int32))
        thresholds.append(tree.threshold.astype(np.float64))
        # value is (n_nodes, 1, n_classes); take P(class 1), normalized.
        raw = tree.value[:, 0, :]
        total = raw.sum(axis=1, keepdims=True)
        probability = np.divide(
            raw[:, 1:2], total, out=np.zeros_like(raw[:, 1:2]), where=total > 0
        )
        values.append(probability.ravel().astype(np.float64))
        starts.append(starts[-1] + tree.node_count)

    names = feature_names or list(getattr(model, "_sorinity_feature_names", []))
    return ForestBundle(
        children_left=np.concatenate(lefts),
        children_right=np.concatenate(rights),
        feature=np.concatenate(feats),
        threshold=np.concatenate(thresholds),
        value=np.concatenate(values),
        tree_start=np.asarray(starts, dtype=np.int32),
        feature_names=list(names),
    )


def importances(model, feature_names: list[str], top: int = 15) -> list[tuple[str, float]]:
    """Most informative features first -- the explanation for the report."""
    order = np.argsort(-model.feature_importances_)[:top]
    return [(feature_names[i], float(model.feature_importances_[i])) for i in order]
