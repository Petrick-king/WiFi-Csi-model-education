"""Single-window inference from a raw WiMANS ``.mat`` capture.

This module is the missing bridge between the experiment scripts and a usable
predictor: give it one raw capture and a finished run directory, get the
predicted activity and probabilities back.  It reuses exactly the same
preprocessing and normalisation as ``01_build_cache.py`` / ``CSIDataset``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .cache import FEATURE_KEY
from .csi_io import load_csi_mat
from .dsp import preprocess_sample
from .paths import VARIANTS
from .rigor.common import load_norm, model_from_ckpt

DEFAULT_PREPROCESS = {
    "fs": 50.0,
    "duration": 3.0,
    "native_fs": 1000.0,
    "band_low": 0.5,
    "band_high": 20.0,
    "butter_order": 4,
    "wavelet": "db4",
    "wavelet_level": 4,
}


def _run_meta(run_dir: Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if result.get("task", "single") != "single":
        raise ValueError(
            "raw-.mat inference currently supports single-user runs only; "
            f"run {run_dir.name!r} has task={result.get('task')!r}"
        )
    return result


def _cache_meta(run_dir: Path, result: dict, cache_dir: str | Path | None = None) -> dict | None:
    if cache_dir is not None:
        path = Path(cache_dir) / "meta.json"
    else:
        cache = result.get("data", {}).get("cache")
        if not cache:
            return None
        path = Path(cache) / "meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def preprocess_config(
    run_dir: str | Path,
    result: dict | None = None,
    cache_dir: str | Path | None = None,
) -> dict:
    """Return the preprocessing config stored with the training cache."""
    run_dir = Path(run_dir)
    result = result or _run_meta(run_dir)
    meta = _cache_meta(run_dir, result, cache_dir)
    cfg = dict(DEFAULT_PREPROCESS)
    if meta and isinstance(meta.get("preprocess"), dict):
        cfg.update(meta["preprocess"])
    return cfg


def variant_features(feats: dict, variant: str) -> np.ndarray:
    """Assemble the channel layout of one cache variant from DSP outputs."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known: {list(VARIANTS)}")
    spec = VARIANTS[variant]
    if spec.get("phase_only"):
        parts = [feats["phase_butter"]]
    else:
        parts = [feats[FEATURE_KEY[spec["amp_filter"]]]]
        if spec["use_phase"]:
            parts.append(feats["phase_butter"])
    return np.concatenate(parts, axis=1).astype(np.float32)


def class_names(
    run_dir: str | Path,
    result: dict | None = None,
    cache_dir: str | Path | None = None,
) -> list[str]:
    run_dir = Path(run_dir)
    result = result or _run_meta(run_dir)
    meta = _cache_meta(run_dir, result, cache_dir)
    if meta and meta.get("class_names"):
        return list(meta["class_names"])
    n = len(result.get("test", {}).get("per_class_f1", {}))
    return [f"class_{i}" for i in range(n)]


@torch.no_grad()
def predict_features(
    x: np.ndarray,
    run_dir: str | Path,
    *,
    topk: int = 3,
    tta_shifts: list[int] | None = None,
    cache_dir: str | Path | None = None,
) -> dict:
    """Classify one already-preprocessed window ``(T, C)``."""
    run_dir = Path(run_dir)
    result = _run_meta(run_dir)
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    model = model_from_ckpt(ckpt)
    mean, std = load_norm(run_dir)

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected (T, C), got shape {x.shape}")
    if x.shape[1] != mean.shape[0]:
        raise ValueError(
            f"channel mismatch: window has {x.shape[1]}, run expects {mean.shape[0]}"
        )
    x = (x - mean) / np.maximum(std, 1e-6)
    x = np.clip(x, -10.0, 10.0)
    tensor = torch.from_numpy(x)[None]

    shifts = tta_shifts or [0]
    probs = torch.stack(
        [torch.softmax(model(torch.roll(tensor, sh, dims=1)), dim=1) for sh in shifts]
    ).mean(0)[0].numpy()

    order = np.argsort(probs)[::-1][: max(1, int(topk))]
    names = class_names(run_dir, result, cache_dir)
    top = [
        {
            "class_index": int(i),
            "class_name": names[int(i)] if int(i) < len(names) else f"class_{int(i)}",
            "probability": float(probs[int(i)]),
        }
        for i in order
    ]
    return {
        "predicted_class": top[0]["class_index"],
        "class_name": top[0]["class_name"],
        "confidence": top[0]["probability"],
        "topk": top,
        "probabilities": probs.tolist(),
        "run": result["run"],
        "variant": result["variant"],
    }


def predict_mat(
    mat_path: str | Path,
    run_dir: str | Path,
    *,
    topk: int = 3,
    tta_shifts: list[int] | None = None,
    cache_dir: str | Path | None = None,
) -> dict:
    """Preprocess one raw WiMANS ``.mat`` capture and classify it."""
    run_dir = Path(run_dir)
    result = _run_meta(run_dir)
    variant = result["variant"]
    spec = VARIANTS[variant]
    cfg = preprocess_config(run_dir, result, cache_dir)
    cfg["use_phase"] = bool(spec["use_phase"] or spec.get("phase_only"))

    h, timestamps = load_csi_mat(mat_path)
    feats = preprocess_sample(h, timestamps, cfg)
    x = variant_features(feats, variant)
    out = predict_features(
        x, run_dir, topk=topk, tta_shifts=tta_shifts, cache_dir=cache_dir
    )
    out["source"] = str(Path(mat_path))
    return out
