"""Figures for the "digital filtering" chapter.

Produces:
  * phase vs subcarrier before/after sanitization (shows the CFO/STO ramp);
  * amplitude of one CSI stream: raw vs Butterworth vs wavelet;
  * power spectral density of the three variants.

    python scripts/05_preprocess_demo.py --label act_1_2 --channel 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from wimans_har.csi_io import load_csi_mat  # noqa: E402
from wimans_har.dsp import (  # noqa: E402
    butter_bandpass,
    preprocess_sample,
    sanitize_phase,
)
from wimans_har.paths import FIGURES_DIR, MAT_DIR  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="act_1_2")
    p.add_argument("--channel", type=int, default=40)
    p.add_argument("--rx", type=int, default=1)
    p.add_argument("--tx", type=int, default=1)
    p.add_argument("--subcarrier", type=int, default=10)
    p.add_argument("--fs", type=float, default=50.0)
    p.add_argument("--out", default=str(FIGURES_DIR / "preprocessing"))
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    h, ts = load_csi_mat(MAT_DIR / f"{args.label}.mat")
    ts = ts - ts[0]

    cfg = {
        "fs": args.fs,
        "duration": 3.0,
        "native_fs": 1000.0,
        "band_low": 0.5,
        "band_high": 20.0,
        "butter_order": 4,
        "wavelet": "db4",
        "wavelet_level": 4,
        "use_phase": True,
    }
    feats = preprocess_sample(h, ts, cfg)
    t = np.arange(feats["amp_raw"].shape[0]) / args.fs

    # ------------------------------------------------------------------
    # 1. Phase sanitization across subcarriers (one packet, one link)
    # ------------------------------------------------------------------
    phase = np.angle(h).astype(np.float32)
    clean = sanitize_phase(h)
    pkt = int(0.5 * len(h))
    raw_row = np.unwrap(phase[pkt, args.rx, args.tx, :])
    clean_row = clean[pkt, args.rx, args.tx, :]
    sc = np.arange(raw_row.size)

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(sc, raw_row, "o-", ms=3, label="raw phase (CFO + STO ramp)")
    ax.plot(sc, clean_row, "s-", ms=3, label="after linear-fit removal")
    ax.set_xlabel("subcarrier index")
    ax.set_ylabel("phase, rad")
    ax.set_title(f"Phase sanitization, sample {args.label}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "phase_sanitization_subcarriers.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Amplitude of one CSI stream: raw vs Butterworth vs wavelet
    # ------------------------------------------------------------------
    ch = args.channel
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
    for ax, key, title in zip(
        axes,
        ["amp_raw", "amp_butter", "amp_wavelet"],
        [
            "resampling only (baseline)",
            "Butterworth band-pass 0.5-20 Hz",
            "wavelet denoising (db4, VisuShrink)",
        ],
    ):
        ax.plot(t, feats[key][:, ch], lw=1.1)
        ax.set_ylabel("amplitude")
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time, s")
    fig.suptitle(f"CSI stream #{ch}, sample {args.label}")
    fig.tight_layout()
    fig.savefig(out / "amplitude_filters.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Power spectral density
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for key, label in [
        ("amp_raw", "raw"),
        ("amp_butter", "Butterworth"),
        ("amp_wavelet", "wavelet"),
    ]:
        f, pxx = signal.welch(
            feats[key][:, ch], fs=args.fs, nperseg=min(128, feats[key].shape[0])
        )
        ax.semilogy(f, pxx + 1e-12, label=label, lw=1.3)
    ax.axvspan(0.5, 20, color="tab:green", alpha=0.08, label="pass band")
    ax.set_xlabel("frequency, Hz")
    ax.set_ylabel("PSD")
    ax.set_title("Effect of filtering on the CSI spectrum")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "psd_filters.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Sanitized phase vs time (motion signature)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(t, feats["phase_butter"][:, ch], lw=0.9)
    ax.set_xlabel("time, s")
    ax.set_ylabel("residual phase, rad")
    ax.set_title("Sanitized + band-passed phase of the same CSI stream")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "phase_clean_time.png", dpi=180)
    plt.close(fig)

    print(f"[demo] figures saved to {out}")


if __name__ == "__main__":
    main()
