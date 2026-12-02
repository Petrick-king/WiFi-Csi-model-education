"""Splits, channel normalisation and the PyTorch dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .annotations import load_meta


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def _safe_stratified_split(indices, strat, test_size, seed):
    """``train_test_split`` with a graceful fallback for tiny classes."""
    try:
        return train_test_split(
            indices, test_size=test_size, stratify=strat, random_state=seed
        )
    except ValueError:
        return train_test_split(indices, test_size=test_size, random_state=seed)


def _group_split(groups, indices, *, val_size, test_size, seed):
    """Assign whole recording sessions to train/val/test.

    Every session contains all activity classes, so a session-level random
    split keeps the class distribution balanced while removing temporal
    leakage between neighbouring 3-s clips.
    """
    uniq = np.unique(groups[indices])
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = 0 if test_size <= 0 else max(1, int(round(n * test_size)))
    n_val = 0 if val_size <= 0 else max(1, int(round(n * val_size)))
    if n_test + n_val >= n:
        n_test = max(1, n // 5)
        n_val = max(1, n // 5)

    test_g = set(uniq[:n_test].tolist())
    val_g = set(uniq[n_test : n_test + n_val].tolist())
    mask = np.isin(groups[indices], list(test_g | val_g))
    rest, held = indices[~mask], indices[mask]
    test = held[np.isin(groups[held], list(test_g))]
    val = held[np.isin(groups[held], list(val_g))]
    return rest, val, test


def split_indices(
    meta: dict,
    *,
    mode: str = "within",
    seed: int = 39,
    val_size: float = 0.15,
    test_size: float = 0.15,
    test_env: str = "classroom",
    test_band: str = "5",
) -> dict[str, np.ndarray]:
    """Build train/val/test index arrays.

    Modes
    -----
    ``within``     : session-level split over all environments/bands
                     (default, leakage-free protocol).
    ``within_clip``: random clip-level split, comparable with the WiMANS
                     benchmark but optimistic because neighbouring windows of
                     the same recording can land in different splits.
    ``cross_env``  : train on two rooms, test on a third room -- the
                     cross-domain generalisation protocol.
    ``cross_band`` : train on 2.4 GHz, test on 5 GHz.
    """
    labels = np.asarray(meta["labels"])
    n = len(labels)
    idx = np.arange(n)
    strat = labels if labels.ndim == 1 else np.asarray(meta["num_users"])
    groups = np.asarray(meta.get("groups", [str(i) for i in idx]))
    env = np.asarray(meta["environment"])
    band = np.asarray(meta["band"])

    if mode == "within":
        train, val, test = _group_split(
            groups, idx, val_size=val_size, test_size=test_size, seed=seed
        )
    elif mode == "within_clip":
        train_val, test = _safe_stratified_split(idx, strat, test_size, seed)
        strat_tv = strat[train_val]
        train, val = _safe_stratified_split(
            train_val, strat_tv, val_size / (1.0 - test_size), seed
        )
    elif mode == "cross_env":
        test = idx[env == test_env]
        rest = idx[env != test_env]
        train, val, _ = _group_split(
            groups, rest, val_size=val_size, test_size=0.0, seed=seed
        )
    elif mode == "cross_band":
        test = idx[band == test_band]
        rest = idx[band != test_band]
        train, val, _ = _group_split(
            groups, rest, val_size=val_size, test_size=0.0, seed=seed
        )
    else:
        raise ValueError(f"unknown split mode {mode!r}")

    return {
        "train": np.sort(train),
        "val": np.sort(val),
        "test": np.sort(test),
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Normalisation statistics (computed on the training split only)
# ---------------------------------------------------------------------------
def channel_stats(path: str | Path, indices: np.ndarray, chunk: int = 128):
    """Return per-channel ``mean`` and ``std`` over ``indices``.

    Accumulated in float64 so that the statistics are stable for 10^3 samples
    and 270-540 channels.
    """
    arr = np.load(str(path), mmap_mode="r")
    c = arr.shape[-1]
    total = np.zeros(c, dtype=np.float64)
    total_sq = np.zeros(c, dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk):
        sel = indices[start : start + chunk]
        x = np.asarray(arr[sel], dtype=np.float32).reshape(-1, c)
        x = x[np.isfinite(x).all(axis=1)]
        total += x.sum(axis=0, dtype=np.float64)
        total_sq += np.square(x, dtype=np.float64).sum(axis=0)
        count += x.shape[0]
    mean = total / max(count, 1)
    var = total_sq / max(count, 1) - mean**2
    std = np.sqrt(np.maximum(var, 1e-6))
    std = np.maximum(std, 1e-2)
    return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CSIDataset(Dataset):
    """Memory-mapped CSI windows with per-channel standardisation."""

    def __init__(
        self,
        path: str | Path,
        indices: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        task: str = "single",
        augment: bool = False,
        seed: int = 0,
        per_sample_norm: bool = False,
    ):
        self.path = str(path)
        self.arr = np.load(self.path, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.task = task
        self.augment = augment
        self.per_sample_norm = per_sample_norm
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = self.indices[i]
        x = np.asarray(self.arr[j], dtype=np.float32)
        x = (x - self.mean) / self.std
        if self.per_sample_norm:
            x = (x - x.mean(axis=0, keepdims=True)) / (
                x.std(axis=0, keepdims=True) + 1e-3
            )
        np.clip(x, -10.0, 10.0, out=x)

        if self.augment:
            # Random circular time shift (+/- 10 % of the window).
            max_shift = max(1, int(0.1 * x.shape[0]))
            shift = int(self.rng.integers(-max_shift, max_shift + 1))
            if shift:
                x = np.roll(x, shift, axis=0)
            # Additive sensor noise.
            x = x + self.rng.normal(0.0, 0.03, size=x.shape).astype(np.float32)
            # Channel dropout (simulates unstable subcarriers / antennas).
            if self.rng.random() < 0.3:
                n_ch = x.shape[1]
                width = max(4, n_ch // 10)
                start = int(self.rng.integers(0, max(1, n_ch - width)))
                x[:, start : start + width] = 0.0

        y = self.labels[j]
        if self.task == "single":
            return torch.from_numpy(x), torch.tensor(int(y), dtype=torch.long)
        return torch.from_numpy(x), torch.from_numpy(np.asarray(y, dtype=np.float32))


def build_datasets(
    cache_dir: str | Path,
    variant: str,
    *,
    split: str = "within",
    seed: int = 39,
    split_seed: int | None = None,
    val_size: float = 0.15,
    test_size: float = 0.15,
    test_env: str = "classroom",
    test_band: str = "5",
    augment: bool = True,
    per_sample_norm: bool = False,
    band: str | None = None,
) -> tuple[CSIDataset, CSIDataset, CSIDataset, dict]:
    """Create train/val/test datasets for a given cache variant.

    ``band`` optionally restricts every split to one WiFi band (``"2.4"`` or
    ``"5"``).  This is used for band-aware routing: the NIC knows which
    channel it listens to, so a separate model per band is deployable.
    """
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir / "meta.json")
    info = meta["variants"][variant]
    path = cache_dir / info["file"]
    labels = np.asarray(meta["labels"])

    splits = split_indices(
        meta,
        mode=split,
        seed=seed if split_seed is None else split_seed,
        val_size=val_size,
        test_size=test_size,
        test_env=test_env,
        test_band=test_band,
    )

    if band is not None:
        band_arr = np.asarray(meta["band"])
        for key in ("train", "val", "test"):
            selected = splits[key][band_arr[splits[key]] == band]
            if len(selected) == 0:
                raise ValueError(f"no {band} GHz samples in split {key!r}")
            splits[key] = selected

    mean, std = channel_stats(path, splits["train"])
    common = dict(
        path=path,
        labels=labels,
        mean=mean,
        std=std,
        task=meta["task"],
        per_sample_norm=per_sample_norm,
    )
    train = CSIDataset(indices=splits["train"], augment=augment, seed=seed, **common)
    val = CSIDataset(indices=splits["val"], augment=False, seed=seed + 1, **common)
    test = CSIDataset(indices=splits["test"], augment=False, seed=seed + 2, **common)

    info = {
        "meta": meta,
        "variant_info": info,
        "splits": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in splits.items()},
        "num_classes": len(meta["class_names"]),
        "channels": int(info["channels"]),
        "seq_len": int(meta["seq_len"]),
        "task": meta["task"],
        "band": band,
        "mean": mean,
        "std": std,
    }
    return train, val, test, info
