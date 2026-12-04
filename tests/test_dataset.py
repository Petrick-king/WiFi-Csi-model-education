"""Tests for splits, band filtering and the CSI dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from wimans_har.dataset import CSIDataset, build_datasets, split_indices


def make_cache(tmp_path: Path, n: int = 60) -> Path:
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    cache.mkdir()
    arr = rng.normal(size=(n, 20, 4)).astype(np.float16)
    np.save(cache / "v.npy", arr)
    labels = np.array([i % 3 for i in range(n)], dtype=int)
    meta = {
        "task": "single",
        "n_samples": n,
        "ids": [f"s{i}" for i in range(n)],
        "groups": [f"g{i // 3}" for i in range(n)],
        "labels": labels.tolist(),
        "class_names": ["a", "b", "c"],
        "environment": ["classroom" if i % 2 else "meeting_room" for i in range(n)],
        "band": ["2.4" if i % 2 else "5" for i in range(n)],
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
                "description": "test",
            }
        },
    }
    (cache / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return cache


def test_split_indices_are_disjoint(tmp_path):
    cache = make_cache(tmp_path)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    splits = split_indices(meta, mode="within_clip", seed=39)
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert train and val and test
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train) + len(val) + len(test) == len(meta["labels"])


def test_within_split_has_no_shared_sessions(tmp_path):
    cache = make_cache(tmp_path)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    splits = split_indices(meta, mode="within", seed=39)
    groups = np.asarray(meta["groups"])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (set(groups[splits[a]]) & set(groups[splits[b]]))


def test_cross_env_test_is_one_environment(tmp_path):
    cache = make_cache(tmp_path)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    splits = split_indices(meta, mode="cross_env", test_env="classroom", seed=39)
    env = np.asarray(meta["environment"])
    assert set(env[splits["test"]].tolist()) == {"classroom"}


def test_dataset_normalises_and_returns_tensor(tmp_path):
    cache = make_cache(tmp_path)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    mean = np.zeros(4, dtype=np.float32)
    std = np.ones(4, dtype=np.float32)
    ds = CSIDataset(
        cache / "v.npy",
        np.arange(10),
        np.asarray(meta["labels"]),
        mean,
        std,
        task="single",
    )
    x, y = ds[0]
    assert isinstance(x, torch.Tensor)
    assert x.shape == (20, 4)
    assert y.dtype == torch.long
    assert torch.isfinite(x).all()


def test_band_filtering_has_no_leakage(tmp_path):
    cache = make_cache(tmp_path)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    train, val, test, info = build_datasets(
        cache, "v", split="within_clip", seed=39, band="2.4"
    )
    band = np.asarray(meta["band"])
    for ds, name in [(train, "train"), (val, "val"), (test, "test")]:
        assert len(ds) > 0
        assert set(band[ds.indices].tolist()) == {"2.4"}
    assert info["band"] == "2.4"


def test_split_seed_keeps_test_set_fixed(tmp_path):
    cache = make_cache(tmp_path)
    _, _, _, info_a = build_datasets(
        cache, "v", split="within_clip", seed=40, split_seed=39
    )
    _, _, _, info_b = build_datasets(
        cache, "v", split="within_clip", seed=41, split_seed=39
    )
    assert info_a["splits"]["test"] == info_b["splits"]["test"]
    assert info_a["splits"]["train"] == info_b["splits"]["train"]
