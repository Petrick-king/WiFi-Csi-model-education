"""Shared helpers for the extra experiments.

These functions only *read* artefacts produced by the baseline pipeline
(``result.json``, ``model.pt``, ``norm_stats.npz``, ``split.json``) and build
datasets with the existing ``CSIDataset``; the baseline code is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..annotations import load_meta
from ..dataset import CSIDataset
from ..models.registry import build_model


# ---------------------------------------------------------------------------
# Reading a trained run
# ---------------------------------------------------------------------------
def load_run(run_dir: str | Path) -> tuple[dict, dict]:
    """Return ``(result.json, model.pt)`` for a finished run."""
    run_dir = Path(run_dir)
    with open(run_dir / "result.json", "r", encoding="utf-8") as f:
        result = json.load(f)
    ckpt = torch.load(
        run_dir / "model.pt", map_location="cpu", weights_only=False
    )
    return result, ckpt


def model_from_ckpt(ckpt: dict) -> torch.nn.Module:
    model = build_model(
        ckpt["model"],
        in_channels=ckpt["channels"],
        num_classes=ckpt["num_classes"],
        width=ckpt.get("width", 1.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_norm(run_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(run_dir) / "norm_stats.npz")
    return data["mean"], data["std"]


def load_splits(run_dir: str | Path) -> dict:
    with open(Path(run_dir) / "split.json", "r", encoding="utf-8") as f:
        return json.load(f)["splits"]


def load_meta_for_run(cache_dir: str | Path) -> dict:
    return load_meta(Path(cache_dir) / "meta.json")


# ---------------------------------------------------------------------------
# Datasets / inference
# ---------------------------------------------------------------------------
def make_dataset(
    cache_dir: str | Path,
    variant: str,
    indices,
    meta: dict,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    augment: bool = False,
) -> CSIDataset:
    info = meta["variants"][variant]
    return CSIDataset(
        Path(cache_dir) / info["file"],
        np.asarray(indices, dtype=np.int64),
        np.asarray(meta["labels"]),
        mean,
        std,
        task=meta["task"],
        augment=augment,
    )


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    dataset,
    *,
    batch_size: int = 128,
    transform=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return ``(logits, targets)`` as numpy arrays.

    ``transform`` receives a ``(B, T, C)`` float tensor and returns the
    corrupted tensor (used by the robustness experiment).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logits, targets = [], []
    for x, y in loader:
        if transform is not None:
            x = transform(x)
        logits.append(model(x).cpu().numpy())
        targets.append(y.cpu().numpy())
    return np.concatenate(logits, axis=0), np.concatenate(targets, axis=0)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def summarize_run(run_dir: str | Path) -> dict:
    """Flat dictionary with the fields used by the aggregate tables."""
    run_dir = Path(run_dir)
    result, _ = load_run(run_dir)
    test = result["test"]
    bench = result.get("bench") or {}
    return {
        "run": result["run"],
        "variant": result["variant"],
        "model": result["model"],
        "seed": result["seed"],
        "split": result["split"]["mode"],
        "accuracy": test.get("accuracy", test.get("subset_accuracy")),
        "macro_f1": test["macro_f1"],
        "weighted_f1": test.get("weighted_f1"),
        "params": bench.get("parameters"),
        "latency_ms": (bench.get("batch_1") or {}).get("latency_mean_ms"),
        "train_seconds": result["training"]["seconds"],
        "epochs_run": result["training"]["epochs_run"],
        "best_epoch": result["training"]["best_epoch"],
        "device": result.get("hyperparameters", {}).get("device", "cpu"),
    }
