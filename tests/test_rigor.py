"""Tests for transfer utilities and bootstrap statistics."""

from __future__ import annotations

import numpy as np

from wimans_har.rigor.stats import bootstrap_ci, macro_f1, paired_difference
from wimans_har.rigor.transfer import stratified_subset, target_split


def make_meta(n: int = 60):
    return {
        "environment": ["meeting_room" if i % 2 else "classroom" for i in range(n)],
        "band": ["2.4"] * n,
        "groups": [f"g{i // 5}" for i in range(n)],
        "labels": [i % 3 for i in range(n)],
        "num_users": ["1"] * n,
    }


def test_target_split_disjoint_and_complete():
    meta = make_meta()
    pool, val, test = target_split(meta, env="meeting_room", seed=39)
    assert len(pool) + len(val) + len(test) == 30
    assert not (set(pool) & set(val))
    assert not (set(pool) & set(test))
    assert not (set(val) & set(test))
    assert set(np.asarray(meta["environment"])[test].tolist()) == {"meeting_room"}


def test_stratified_subset_keeps_classes():
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    idx = np.arange(len(labels))
    sub = stratified_subset(idx, labels, 0.34, seed=0)
    assert set(labels[sub].tolist()) == {0, 1, 2}
    assert len(sub) == 3  # at least one per class


def test_bootstrap_ci_and_paired_difference():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    p = y.copy()
    lo, hi = bootstrap_ci(y, p, n_boot=50, seed=0)
    assert lo == hi == 1.0
    assert macro_f1(y, p) == 1.0
    d = paired_difference([0.5, 0.6], [0.4, 0.5])
    assert abs(d["mean"] - 0.1) < 1e-9
    assert d["n"] == 2
