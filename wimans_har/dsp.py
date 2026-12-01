"""Digital signal processing for Wi-Fi CSI.

Physical background
-------------------
An Intel-5300 NIC reports, for every received packet ``t``, a complex channel
matrix ``H[t, rx, tx, sc]`` (3x3 antenna links x 30 OFDM subcarriers).  For a
narrowband subcarrier the channel is

    H = sum_l  a_l * exp(-j * 2*pi * f * tau_l)

so both the amplitude ``|H|`` and the phase ``angle(H)`` carry motion
information.  The *raw* phase, however, is unusable because the receiver and
transmitter clocks are not synchronised: every packet picks up an unknown
constant phase offset (CFO) plus a linear-in-subcarrier term (STO/SFO).  The
standard remedy ("phase sanitization", Sen et al. 2013) is to remove the
linear trend fitted across the subcarrier index of each packet.

The functions below implement:

  * ``sanitize_phase``  - linear-fit removal of CFO/STO per packet and link;
  * ``butter_bandpass`` - zero-phase Butterworth band-pass (motion band);
  * ``wavelet_denoise`` - universal-threshold soft wavelet shrinkage;
  * ``resample_uniform`` - timestamp-aware interpolation + anti-aliased
    decimation to a fixed sampling grid.

All functions are vectorised over channels and process ``(n_samples, n_ch)``
arrays, with time on axis 0.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy import signal


# ---------------------------------------------------------------------------
# Phase sanitization
# ---------------------------------------------------------------------------
def sanitize_phase(
    h: np.ndarray,
    rel_threshold: float = 0.2,
    weight_floor: float = 1e-3,
) -> np.ndarray:
    """Remove the linear-in-subcarrier term from CSI phase.

    Parameters
    ----------
    h:
        Complex CSI ``(n_packets, n_rx, n_tx, n_subcarriers)``.
    rel_threshold:
        A subcarrier is valid if its amplitude is at least ``rel_threshold``
        times the median amplitude of its antenna link.
    weight_floor:
        Lower bound of the least-squares weights.

    Returns
    -------
    np.ndarray
        Residual phase with the per-packet linear trend (CFO + STO) removed.
        Shape is identical to the input.

    Notes
    -----
    Two practical issues make the naive ``unwrap(angle(H))`` fragile:

    1. a subcarrier in a deep fade reports a *random* phase, and one such
       outlier adds a spurious 2*pi step that propagates to all higher
       subcarriers after unwrapping;
    2. the absolute phase is only defined modulo 2*pi.

    We therefore build the phase from *bounded* adjacent differences
    ``d[s] = angle(H[s+1] * conj(H[s]))``, replace differences that touch a
    faded subcarrier by interpolation between valid neighbours, and integrate.
    This keeps the reconstruction free of cumulative 2*pi jumps.  Finally a
    weighted least-squares line ``a*s + b`` is fitted (weights ``|H|^2``,
    i.e. inverse phase-noise variance) and subtracted: the intercept absorbs
    the carrier-frequency offset (CFO), the slope the sampling/timing offset
    (STO/SFO).
    """
    h = np.asarray(h)
    amp = np.abs(h).astype(np.float64)

    # --- phase from bounded adjacent differences --------------------------
    d = np.angle(h[..., 1:] * np.conj(h[..., :-1]))  # (..., n_sc - 1)
    valid_sc = amp >= rel_threshold * np.maximum(
        np.median(amp, axis=-1, keepdims=True), 1e-6
    )
    valid_d = valid_sc[..., :-1] & valid_sc[..., 1:]

    n_d = d.shape[-1]
    idx = np.arange(n_d, dtype=np.float64)
    prev = np.maximum.accumulate(np.where(valid_d, idx, -1.0), axis=-1)
    nxt = np.minimum.accumulate(
        np.where(valid_d, idx, float(n_d))[..., ::-1], axis=-1
    )[..., ::-1]
    prev_c = np.clip(prev, 0, n_d - 1)
    nxt_c = np.clip(nxt, 0, n_d - 1)
    span = np.maximum(nxt_c - prev_c, 1.0)
    frac = (idx - prev_c) / span
    d_prev = np.take_along_axis(d, prev_c.astype(np.int64), axis=-1)
    d_next = np.take_along_axis(d, nxt_c.astype(np.int64), axis=-1)
    d_filled = np.where(valid_d, d, d_prev + (d_next - d_prev) * frac)
    # If a whole link has no valid increments, fall back to the raw ones.
    d_filled = np.where(np.isfinite(d_filled), d_filled, d)

    phi0 = np.angle(h[..., :1])
    p = np.concatenate([phi0, phi0 + np.cumsum(d_filled, axis=-1)], axis=-1)

    # --- weighted linear trend removal -------------------------------------
    n_sc = p.shape[-1]
    s = np.arange(n_sc, dtype=np.float64).reshape((1,) * (p.ndim - 1) + (n_sc,))

    w = np.square(amp)
    w_max = np.maximum(w.max(axis=-1, keepdims=True), 1e-12)
    w = np.maximum(w / w_max, weight_floor)

    w_sum = w.sum(axis=-1, keepdims=True)
    s_mean = (w * s).sum(axis=-1, keepdims=True) / w_sum
    p_mean = (w * p).sum(axis=-1, keepdims=True) / w_sum

    num = (w * (p - p_mean) * (s - s_mean)).sum(axis=-1, keepdims=True)
    den = np.maximum((w * (s - s_mean) ** 2).sum(axis=-1, keepdims=True), 1e-9)
    slope = num / den
    intercept = p_mean - slope * s_mean

    residual = p - (slope * s + intercept)
    return residual.astype(np.float32)


# ---------------------------------------------------------------------------
# Frequency-domain filters
# ---------------------------------------------------------------------------
def butter_bandpass(
    x: np.ndarray,
    fs: float,
    low: float = 0.5,
    high: float = 20.0,
    order: int = 4,
    axis: int = 0,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter (``sosfiltfilt``).

    ``high`` is clipped below Nyquist so that the function is safe for any
    target sampling rate.
    """
    nyq = fs / 2.0
    high = min(high, 0.95 * nyq)
    low = max(low, 1e-3)
    if low >= high:
        return x.astype(np.float32, copy=True)

    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    # ``sosfiltfilt`` needs a pad long enough for the high-pass time constant;
    # the scipy default is too short for a 0.5 Hz cut-off.
    padlen = int(max(3 * (2 * len(sos) + 1), 0.5 * fs / low))
    padlen = min(padlen, x.shape[axis] - 1)
    y = signal.sosfiltfilt(sos, x, axis=axis, padlen=padlen, padtype="odd")
    return y.astype(np.float32, copy=False)


def wavelet_denoise(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    mode: str = "soft",
) -> np.ndarray:
    """Wavelet shrinkage denoising with the universal (VisuShrink) threshold.

    Parameters
    ----------
    x:
        ``(n_samples, n_channels)`` signal; filtering is applied along axis 0.
    wavelet:
        Mother wavelet, ``db4`` by default (good time-frequency localisation
        for transient human motions).
    level:
        Decomposition level.
    mode:
        ``"soft"`` or ``"hard"`` thresholding.

    Notes
    -----
    The noise scale is estimated from the finest detail band with the robust
    MAD estimator ``sigma = median(|d1|) / 0.6745``; the threshold is
    ``sigma * sqrt(2 * ln(N))`` (Donoho & Johnstone).
    """
    x = np.asarray(x, dtype=np.float64)
    n_samples = x.shape[0]
    if n_samples < 2 ** (level + 1):
        level = max(1, int(np.floor(np.log2(n_samples))) - 2)

    # pywt operates along the last axis -> work on (channels, time).
    xt = np.ascontiguousarray(x.T)
    coeffs = pywt.wavedec(xt, wavelet, level=level, axis=-1)

    detail = coeffs[-1]
    sigma = np.median(np.abs(detail), axis=-1, keepdims=True) / 0.6745
    sigma = np.maximum(sigma, 1e-8)
    threshold = sigma * np.sqrt(2.0 * np.log(max(n_samples, 2)))

    new_coeffs = [coeffs[0]]
    for c in coeffs[1:]:
        if mode == "hard":
            new_coeffs.append(np.where(np.abs(c) >= threshold, c, 0.0))
        else:
            new_coeffs.append(
                np.sign(c) * np.maximum(np.abs(c) - threshold, 0.0)
            )
    y = pywt.waverec(new_coeffs, wavelet, axis=-1)
    y = y[..., :n_samples]
    return np.ascontiguousarray(y.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Timestamp-aware resampling
# ---------------------------------------------------------------------------
def resample_uniform(
    x: np.ndarray,
    timestamps: np.ndarray,
    duration: float,
    native_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample an irregularly sampled CSI stream onto a fixed time grid.

    Real Intel-5300 captures have missing packets (the median inter-packet
    interval is ~1 ms but gaps of 10-15 ms occur), therefore treating the
    packet index as uniform time is incorrect.  We

    1. linearly interpolate the signal onto a uniform ``native_fs`` grid using
       the packet timestamps,
    2. keep that grid for filtering (anti-aliasing happens later in
       ``resample_poly``).

    Parameters
    ----------
    x:
        ``(n_packets, n_channels)`` signal.
    timestamps:
        ``(n_packets,)`` packet arrival times in seconds (relative).
    duration, native_fs, target_fs:
        Recording length, grid rate, output rate.

    Returns
    -------
    np.ndarray
        ``(round(duration * target_fs), n_channels)`` float32 signal.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    # Keep strictly increasing timestamps.
    keep = np.concatenate(([True], np.diff(t) > 0))
    t = t[keep]
    x = x[keep]

    n_uniform = int(round(duration * native_fs))
    t_uniform = np.arange(n_uniform, dtype=np.float64) / native_fs

    n_ch = x.shape[1]
    out_native = np.empty((n_uniform, n_ch), dtype=np.float32)
    for c in range(n_ch):
        out_native[:, c] = np.interp(t_uniform, t, x[:, c])

    if abs(target_fs - native_fs) < 1e-9:
        return out_native

    # Anti-aliased polyphase decimation, 1000 -> 50 Hz == 1/20.
    # ``padtype="reflect"`` avoids the zero-padding startup transient that
    # otherwise ruins the first ~20 output samples.
    gcd = np.gcd(int(round(native_fs)), int(round(target_fs)))
    up = int(round(target_fs)) // gcd
    down = int(round(native_fs)) // gcd
    y = signal.resample_poly(out_native, up, down, axis=0, padtype="reflect")
    return y.astype(np.float32, copy=False)


def fix_length(x: np.ndarray, length: int) -> np.ndarray:
    """Center-crop or reflect-pad a ``(time, channels)`` array to ``length``."""
    n = x.shape[0]
    if n == length:
        return x
    if n > length:
        start = (n - length) // 2
        return x[start : start + length]
    pad = length - n
    return np.pad(x, ((0, pad), (0, 0)), mode="reflect")


# ---------------------------------------------------------------------------
# Full per-sample preprocessing
# ---------------------------------------------------------------------------
def preprocess_sample(
    h: np.ndarray,
    timestamps: np.ndarray,
    cfg: dict,
) -> dict:
    """Turn one raw complex CSI tensor into the requested feature variants.

    Parameters
    ----------
    h:
        Complex CSI ``(n_packets, 3, 3, 30)``.
    timestamps:
        Packet times in seconds.
    cfg:
        Dictionary with ``fs``, ``duration``, ``native_fs``, ``band_low``,
        ``band_high``, ``butter_order``, ``wavelet``, ``wavelet_level``.

    Returns
    -------
    dict
        ``amp_raw``, ``amp_butter``, ``amp_wavelet`` and (optionally)
        ``phase_butter`` arrays of shape ``(T, C)`` where ``C = 3*3*30``.
    """
    t_packets = timestamps - timestamps[0]
    fs = cfg["fs"]
    native_fs = cfg["native_fs"]
    duration = cfg["duration"]
    length = int(round(fs * duration))
    gcd = np.gcd(int(round(native_fs)), int(round(fs)))

    # Guard interval: drop the first 100 ms, where the AGC of the Intel-5300
    # has not settled yet and the very first packets are strong outliers.
    guard = float(cfg.get("guard_s", 0.1))
    keep = t_packets >= guard
    if keep.sum() > 100:
        h = h[keep]
        t_packets = t_packets[keep] - guard
    duration_eff = float(t_packets[-1])

    def to_native(sig: np.ndarray) -> np.ndarray:
        return resample_uniform(sig, t_packets, duration_eff, native_fs, native_fs)

    def decimate(sig: np.ndarray) -> np.ndarray:
        if abs(fs - native_fs) < 1e-9:
            return sig
        y = signal.resample_poly(
            sig,
            int(round(fs)) // gcd,
            int(round(native_fs)) // gcd,
            axis=0,
            padtype="reflect",
        )
        return y.astype(np.float32, copy=False)

    amp = np.abs(h).astype(np.float32)
    n_pkt, n_rx, n_tx, n_sc = amp.shape
    amp_native = to_native(amp.reshape(n_pkt, n_rx * n_tx * n_sc))
    amp_ds = decimate(amp_native)  # (n_target, C)

    def zero_mean(sig: np.ndarray) -> np.ndarray:
        return sig - sig.mean(axis=0, keepdims=True)

    # Baseline: only (anti-aliased) resampling.  The static amplitude level is
    # kept on purpose: body blocking changes it and it is informative for
    # posture classes (sit_down / lie_down / stand_up).
    out = {"amp_raw": fix_length(amp_ds, length)}

    # --- Butterworth band-pass at the target rate --------------------------
    # This variant deliberately drops the static component and keeps only the
    # 0.5-20 Hz motion band.
    amp_butter = butter_bandpass(
        amp_ds,
        fs,
        cfg["band_low"],
        cfg["band_high"],
        cfg["butter_order"],
    )
    out["amp_butter"] = fix_length(amp_butter, length)

    # --- Wavelet denoising at the target rate (DC preserved) ----------------
    out["amp_wavelet"] = fix_length(
        wavelet_denoise(
            amp_ds,
            wavelet=cfg["wavelet"],
            level=cfg["wavelet_level"],
        ),
        length,
    )

    # --- Phase ------------------------------------------------------------
    if cfg.get("use_phase", False):
        phase = sanitize_phase(h)
        phase_native = to_native(phase.reshape(n_pkt, -1))
        phase_ds = zero_mean(decimate(phase_native))
        phase_ds = butter_bandpass(
            phase_ds,
            fs,
            cfg["band_low"],
            cfg["band_high"],
            cfg["butter_order"],
        )
        out["phase_butter"] = fix_length(phase_ds, length)

    return out
