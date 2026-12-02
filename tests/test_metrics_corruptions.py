"""Metric and corruption tests."""

from __future__ import annotations

import numpy as np

from wimans_har.metrics import compute_metrics, primary_score
from wimans_har.rigor.corruptions import (
    add_noise,
    apply_corruption,
    drop_channels,
    drop_packets,
)


def test_single_label_perfect_metrics():
    y = np.array([0, 1, 2, 0, 1, 2])
    m = compute_metrics(y, y, task="single", class_names=["a", "b", "c"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert len(m["confusion_matrix"]) == 3
    assert primary_score(m, "single") == 1.0


def test_multi_label_metrics_shape():
    y = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
    p = np.array([[0.9, 0.1, 0.1], [0.1, 0.8, 0.7], [0.2, 0.1, 0.9]])
    m = compute_metrics(y, p, task="multi", class_names=["a", "b", "c"])
    assert 0.0 <= m["subset_accuracy"] <= 1.0
    assert 0.0 <= m["micro_f1"] <= 1.0
    assert "per_class_f1" in m


def test_corruptions_preserve_shape():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(150, 270)).astype(np.float32)
    for kind in ["packet_loss", "noise", "channel_dropout"]:
        y = apply_corruption(x, kind, 0.2, rng)
        assert y.shape == x.shape
        assert np.isfinite(y).all()


def test_zero_level_is_identity():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 10)).astype(np.float32)
    assert np.allclose(drop_packets(x, 0.0, rng), x)
    assert np.allclose(add_noise(x, 0.0, rng), x)
    assert np.allclose(drop_channels(x, 0.0, rng), x)


def test_packet_loss_and_channel_dropout_effect():
    rng = np.random.default_rng(0)
    x = np.ones((100, 8), dtype=np.float32)
    y = drop_packets(x, 0.5, rng)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    z = drop_channels(x, 0.5, rng)
    zero_cols = (z == 0).all(axis=0).sum()
    assert zero_cols >= 1
