"""Unit tests for the DSP layer (no dataset required)."""

from __future__ import annotations

import numpy as np

from wimans_har.csi_io import unwrap_timestamp_us
from wimans_har.dsp import (
    butter_bandpass,
    fix_length,
    resample_uniform,
    sanitize_phase,
    wavelet_denoise,
)


def test_timestamp_counter_wrap_is_unwrapped():
    raw = np.array([2**32 - 2000, 2**32 - 1000, 500, 1500], dtype=np.int64)
    ts = unwrap_timestamp_us(raw)
    assert ts.shape == (4,)
    assert np.allclose(ts, [0.0, 0.001, 0.0025, 0.0035])


def test_sanitize_phase_removes_linear_trend():
    rng = np.random.default_rng(0)
    n_pkt, n_sc = 12, 30
    s = np.arange(n_sc)
    phase = 0.25 * s + 0.7  # CFO + STO-like ramp
    h = np.exp(1j * (phase[None, None, None, :] + rng.normal(0, 0.01, (n_pkt, 3, 3, n_sc))))
    residual = sanitize_phase(h.astype(np.complex64))
    assert residual.shape == h.shape
    assert np.isfinite(residual).all()
    # the linear component must be gone; residual is only the tiny noise
    assert np.abs(residual).max() < 0.1


def test_sanitize_phase_survives_deep_fade():
    rng = np.random.default_rng(1)
    h = np.ones((6, 3, 3, 30), dtype=np.complex64)
    h[:, :, :, 7] = 1e-4 * np.exp(1j * rng.normal(size=(6, 3, 3)))  # faded subcarrier
    residual = sanitize_phase(h)
    assert np.isfinite(residual).all()
    assert residual.shape == h.shape


def test_butterworth_passband_and_stopband():
    fs, n = 50.0, 2000
    t = np.arange(n) / fs

    def gain(freq):
        x = np.sin(2 * np.pi * freq * t)[:, None]
        y = butter_bandpass(x, fs, 0.5, 20.0, 4)
        return y[100:-100].std() / x[100:-100].std()

    assert gain(2.0) > 0.9
    assert gain(10.0) > 0.9
    assert gain(0.1) < 0.1
    assert gain(24.0) < 0.1


def test_wavelet_preserves_slow_sine():
    fs, n = 50.0, 600
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 2.0 * t)[:, None]
    y = wavelet_denoise(x, "db4", 4)
    corr = np.corrcoef(x[50:-50, 0], y[50:-50, 0])[0, 1]
    assert corr > 0.95
    assert y.shape == x.shape


def test_resample_uniform_constant_and_length():
    n = 1000
    t = np.arange(n) / 1000.0
    x = np.full((n, 3), 5.0)
    y = resample_uniform(x, t, duration=1.0, native_fs=1000.0, target_fs=50.0)
    assert y.shape == (50, 3)
    assert np.allclose(y, 5.0, atol=1e-5)


def test_fix_length_crop_and_pad():
    x = np.arange(20, dtype=np.float32)[:, None]
    assert fix_length(x, 10).shape == (10, 1)
    assert fix_length(x, 30).shape == (30, 1)
    assert fix_length(x, 20).shape == (20, 1)
    # reflect padding must not introduce NaN
    assert np.isfinite(fix_length(x, 30)).all()
