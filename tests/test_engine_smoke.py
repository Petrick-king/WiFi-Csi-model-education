"""End-to-end smoke test of the training engine on a synthetic cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wimans_har.engine import run_training
from wimans_har.inference import predict_features, variant_features
from wimans_har.utils import resolve_device


def make_cache(tmp_path: Path, n: int = 120, bands=("5",)) -> Path:
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "v.npy", rng.normal(size=(n, 20, 4)).astype(np.float16))
    band = [bands[i % len(bands)] for i in range(n)]
    meta = {
        "task": "single",
        "n_samples": n,
        "ids": [f"s{i}" for i in range(n)],
        "groups": [f"g{i // 3}" for i in range(n)],
        "labels": [i % 3 for i in range(n)],
        "class_names": ["a", "b", "c"],
        "environment": ["classroom"] * n,
        "band": band,
        "num_users": ["1"] * n,
        "fs": 50.0,
        "duration": 3.0,
        "native_fs": 1000.0,
        "seq_len": 20,
        "variants": {
            "v": {
                "file": "v.npy",
                "channels": 4,
                "amp_filter": "butter",
                "use_phase": False,
                "description": "synthetic",
            }
        },
    }
    (cache / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return cache


def test_run_training_smoke(tmp_path):
    cache = make_cache(tmp_path)
    out = tmp_path / "results"
    result = run_training(
        cache_dir=cache,
        variant="v",
        model_name="cnn1d",
        out_root=out,
        epochs=1,
        batch_size=8,
        patience=2,
        seed=1,
        split="within_clip",
        band="5",
        threads=1,
        bench=False,
        device="cpu",
        run_name="smoke",
    )
    assert result["run"] == "smoke"
    assert 0.0 <= result["test"]["accuracy"] <= 1.0
    assert (out / "smoke" / "result.json").exists()
    assert (out / "smoke" / "model.pt").exists()
    assert result["data"]["band"] == "5"

    pred = predict_features(np.random.default_rng(1).normal(size=(20, 4)), out / "smoke")
    assert pred["class_name"] in {"a", "b", "c"}
    assert 0.0 <= pred["confidence"] <= 1.0
    assert abs(sum(pred["probabilities"]) - 1.0) < 1e-5


def test_variant_features_layout():
    feats = {
        "amp_raw": np.zeros((5, 3), dtype=np.float32),
        "amp_butter": np.ones((5, 3), dtype=np.float32),
        "amp_wavelet": np.full((5, 3), 2.0, dtype=np.float32),
        "phase_butter": np.full((5, 3), 3.0, dtype=np.float32),
    }
    assert variant_features(feats, "amp_butter").shape == (5, 3)
    amp_phase = variant_features(feats, "amp_phase")
    assert amp_phase.shape == (5, 6)
    assert np.allclose(amp_phase[:, :3], 1.0)
    assert np.allclose(amp_phase[:, 3:], 3.0)
    assert variant_features(feats, "phase_only").shape == (5, 3)


def test_resolve_device_cpu():
    assert resolve_device("cpu").type == "cpu"


def test_run_training_band_and_split(tmp_path):
    cache = make_cache(tmp_path, n=180, bands=("2.4", "5"))
    out = tmp_path / "results"
    result = run_training(
        cache_dir=cache,
        variant="v",
        model_name="cnn1d",
        out_root=out,
        epochs=1,
        batch_size=8,
        patience=2,
        seed=40,
        split_seed=39,
        split="within",
        band="2.4",
        threads=1,
        bench=False,
        device="cpu",
    )
    assert "__sp39" in result["run"]
    assert result["split"]["mode"] == "within"
    assert result["split"]["seed"] == 39
    assert result["data"]["band"] == "2.4"
    assert result["test"]["accuracy"] >= 0.0
    assert (out / result["run"] / "result.json").exists()
