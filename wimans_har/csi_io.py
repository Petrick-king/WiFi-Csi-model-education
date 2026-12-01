"""Reading raw WiMANS CSI files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

EXPECTED_SHAPE = (3, 3, 30)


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

    ts = np.fromiter(
        (float(int(t.timestamp_low)) for t in traces), dtype=np.float64, count=len(traces)
    )
    # Intel-5300 ``timestamp_low`` is a 32-bit microsecond counter.
    ts = (ts - ts[0]) / 1e6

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
