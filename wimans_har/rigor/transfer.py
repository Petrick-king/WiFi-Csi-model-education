"""Utilities for the cross-environment transfer experiment.

The base model is trained on two rooms (the existing ``cross_env`` run) and
then adapted to a third, unseen room.  We study two adaptation mechanisms:

* test-time normalisation (TTN): recompute the per-channel mean/std on
  *unlabelled* target data, no gradient updates;
* fine-tuning: a few epochs on a small labelled fraction of the target room.
"""

from __future__ import annotations

import numpy as np


def target_split(
    meta: dict,
    env: str = "meeting_room",
    seed: int = 39,
    test_frac: float = 0.2,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the recordings of one environment into pool/val/test.

    The split is session-level (``act_X``), so the target test sessions are
    never seen during fine-tuning.
    """
    env_arr = np.asarray(meta["environment"])
    idx = np.flatnonzero(env_arr == env)
    groups = np.asarray(meta["groups"])[idx]

    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test_g = set(uniq[:n_test].tolist())
    val_g = set(uniq[n_test : n_test + n_val].tolist())
    pool_g = set(uniq[n_test + n_val :].tolist())

    test = idx[np.isin(groups, list(test_g))]
    val = idx[np.isin(groups, list(val_g))]
    pool = idx[np.isin(groups, list(pool_g))]
    return pool, val, test


def stratified_subset(
    indices: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Take ``fraction`` of every class (at least one sample per class)."""
    if fraction >= 1.0:
        return np.sort(indices)
    rng = np.random.default_rng(seed)
    selected = []
    for cls in np.unique(labels[indices]):
        cls_idx = indices[labels[indices] == cls].copy()
        rng.shuffle(cls_idx)
        k = max(1, int(round(len(cls_idx) * fraction)))
        selected.append(cls_idx[:k])
    return np.sort(np.concatenate(selected))


def unlabeled_indices(
    meta: dict, env: str = "meeting_room", limit: int | None = None
) -> np.ndarray:
    """All indices of an environment (used for unsupervised TTN statistics)."""
    idx = np.flatnonzero(np.asarray(meta["environment"]) == env)
    if limit is not None:
        idx = idx[:limit]
    return idx
