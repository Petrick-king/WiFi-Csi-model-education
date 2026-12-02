"""Synthetic corruptions of a CSI window for robustness experiments.

The corruptions are applied *after* the standard per-channel normalisation,
so the noise level is expressed in standard deviations and is comparable
across variants.
"""

from __future__ import annotations

import numpy as np

CORRUPTIONS = ("packet_loss", "noise", "channel_dropout")

#: Default severity grid used by ``scripts/12_robustness.py``.
APPLY_LEVELS = {
    "packet_loss": [0.0, 0.05, 0.10, 0.20, 0.30, 0.40],
    "noise": [0.0, 0.05, 0.10, 0.20, 0.40, 0.80],
    "channel_dropout": [0.0, 0.05, 0.10, 0.20, 0.30, 0.40],
}


def drop_packets(x: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate lost Wi-Fi packets with sample-and-hold interpolation.

    ``level`` is the fraction of time steps to remove (0..0.9).  The receiver
    holds the last received CSI value until the next packet arrives — this is
    close to what a real NIC does between reports.
    """
    if level <= 0:
        return x
    n = int(round(level * x.shape[0]))
    if n <= 0:
        return x
    n = min(n, x.shape[0] - 1)
    missing = rng.choice(x.shape[0], size=n, replace=False)
    valid = np.ones(x.shape[0], dtype=bool)
    valid[missing] = False
    pos = np.where(valid, np.arange(x.shape[0]), 0)
    pos = np.maximum.accumulate(pos)
    return x[pos]


def add_noise(x: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise with standard deviation ``level``."""
    if level <= 0:
        return x
    return x + rng.normal(0.0, level, size=x.shape).astype(np.float32)


def drop_channels(
    x: np.ndarray, level: float, rng: np.random.Generator
) -> np.ndarray:
    """Zero a random fraction of CSI channels (failed antenna/subcarrier)."""
    if level <= 0:
        return x
    n = int(round(level * x.shape[1]))
    if n <= 0:
        return x
    n = min(n, x.shape[1] - 1)
    cols = rng.choice(x.shape[1], size=n, replace=False)
    y = x.copy()
    y[:, cols] = 0.0
    return y


def apply_corruption(
    x: np.ndarray, kind: str, level: float, rng: np.random.Generator
) -> np.ndarray:
    if kind == "packet_loss":
        return drop_packets(x, level, rng)
    if kind == "noise":
        return add_noise(x, level, rng)
    if kind == "channel_dropout":
        return drop_channels(x, level, rng)
    raise ValueError(f"unknown corruption {kind!r}")
