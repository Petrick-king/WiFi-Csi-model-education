"""Reading raw WiMANS CSI files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

EXPECTED_SHAPE = (3, 3, 30)


def unwrap_timestamp_us(raw: np.ndarray) -> np.ndarray:
    """Convert the 32-bit Intel-5300 microsecond counter to seconds.

    ``timestamp_low`` wraps every ~71.6 minutes.  A capture that crosses the
    wrap must not lose all packets after it, so differences are unwrapped
    modulo ``2**32`` before integration.
    """
    raw = np.asarray(raw, dtype=np.int64)
    if raw.size == 0:
        return np.empty(0, dtype=np.float64)
    diff = np.diff(raw)
    diff = np.where(diff < -(2**31), diff + 2**32, diff)
    diff = np.where(diff > 2**31, diff - 2**32, diff)
    return np.concatenate(([0], np.cumsum(diff))) / 1e6


def load_csi_mat(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an Intel-5300 CSI capture stored in a WiMANS ``*.mat`` file.

    Returns
    -------
    h:
        Complex CSI of shape ``(n_packets, 3, 3, 30)`` (numpy complex64).
    timestamps:
        Packet arrival times in **seconds** relative to the first packet.

    Raises
    ------
    ValueError
        If the stored CSI has an unexpected shape (corrupted capture).
    """
    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    traces = np.atleast_1d(mat["trace"])

    raw_ts = np.fromiter(
        (int(t.timestamp_low) for t in traces),
        dtype=np.int64,
        count=len(traces),
    )
    ts = unwrap_timestamp_us(raw_ts)

    first = np.asarray(traces[0].csi)
    if first.shape != EXPECTED_SHAPE:
        raise ValueError(f"unexpected CSI shape {first.shape} in {path}")

    h = np.empty((len(traces),) + EXPECTED_SHAPE, dtype=np.complex64)
    for i, t in enumerate(traces):
        csi = np.asarray(t.csi)
        if csi.shape != EXPECTED_SHAPE:
            raise ValueError(f"unexpected CSI shape {csi.shape} in {path}")
        h[i] = csi
    return h, ts


def load_amplitude_npy(path: str | Path) -> np.ndarray:
    """Load the amplitude cache shipped with WiMANS (``(time, 3, 3, 30)``)."""
    return np.load(str(path))
