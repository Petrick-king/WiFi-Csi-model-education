"""Building a compact, memory-mappable feature cache from the raw .mat files.

One pass over the raw captures produces every preprocessing variant required by
the ablation study.  Each variant is stored as a ``float16`` array of shape
``(n_samples, seq_len, n_channels)`` so that training never has to touch the
25 GB of raw ``.mat`` data again.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .annotations import build_meta, load_annotation, save_meta, select_samples
from .csi_io import load_csi_mat
from .dsp import preprocess_sample
from .paths import MAT_DIR, VARIANTS

FEATURE_KEY = {
    "none": "amp_raw",
    "butter": "amp_butter",
    "wavelet": "amp_wavelet",
}


def _worker(job):
    idx, mat_path, cfg, need_phase = job
    h, ts = load_csi_mat(mat_path)
    feats = preprocess_sample(h, ts, {**cfg, "use_phase": need_phase})
    return idx, feats


def build_cache(
    out_dir: str | Path,
    *,
    task: str = "single",
    variants: list[str] | None = None,
    fs: float = 50.0,
    duration: float = 3.0,
    native_fs: float = 1000.0,
    band_low: float = 0.5,
    band_high: float = 20.0,
    butter_order: int = 4,
    wavelet: str = "db4",
    wavelet_level: int = 4,
    bands: tuple[str, ...] = ("2.4", "5"),
    environments: tuple[str, ...] = (
        "classroom",
        "meeting_room",
        "empty_room",
    ),
    users: tuple[str, ...] = ("1",),
    limit: int | None = None,
    workers: int = 8,
    force: bool = False,
    annotation: str | Path | None = None,
) -> Path:
    """Create (or reuse) a cache directory with one ``.npy`` per variant."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = list(variants or ["amp_raw", "amp_butter", "amp_wavelet", "amp_phase"])
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {unknown}; known: {list(VARIANTS)}")

    if task == "multi" and tuple(users) == ("1",):
        users = ("1", "2", "3", "4", "5")

    df = select_samples(
        load_annotation(annotation) if annotation else load_annotation(),
        bands=bands,
        environments=environments,
        users=users,
        task=task,
        limit=limit,
    )
    n = len(df)
    seq_len = int(round(fs * duration))
    n_amp_ch = 3 * 3 * 30

    cfg = {
        "fs": fs,
        "duration": duration,
        "native_fs": native_fs,
        "band_low": band_low,
        "band_high": band_high,
        "butter_order": butter_order,
        "wavelet": wavelet,
        "wavelet_level": wavelet_level,
    }

    meta = build_meta(df, task, fs=fs, duration=duration, native_fs=native_fs)
    meta["preprocess"] = cfg
    meta["variants"] = {}
    meta["failed"] = []

    arrays = {}
    to_build = []
    for v in variants:
        spec = VARIANTS[v]
        if spec.get("phase_only"):
            n_ch = n_amp_ch
        else:
            n_ch = n_amp_ch * (2 if spec["use_phase"] else 1)
        path = out_dir / f"{v}.npy"
        if path.exists() and not force:
            old = np.load(path, mmap_mode="r")
            if old.shape == (n, seq_len, n_ch):
                arrays[v] = old
                meta["variants"][v] = {
                    "file": path.name,
                    "channels": n_ch,
                    "amp_filter": spec["amp_filter"],
                    "use_phase": spec["use_phase"],
                    "description": spec["description"],
                }
                tqdm.write(f"[cache] reusing {path.name} {old.shape}")
                continue
            del old
        arrays[v] = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(n, seq_len, n_ch)
        )
        to_build.append(v)
        meta["variants"][v] = {
            "file": path.name,
            "channels": n_ch,
            "amp_filter": spec["amp_filter"],
            "use_phase": spec["use_phase"],
            "description": spec["description"],
        }

    todo = to_build
    need_phase = any(VARIANTS[v]["use_phase"] for v in todo)
    if not todo:
        save_meta(meta, out_dir / "meta.json")
        tqdm.write("[cache] nothing to do")
        return out_dir

    jobs = [
        (i, str(MAT_DIR / f"{label}.mat"), cfg, need_phase)
        for i, label in enumerate(df["label"].tolist())
    ]

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for idx, feats in tqdm(
            pool.map(_worker, jobs, chunksize=8),
            total=len(jobs),
            desc="[cache] preprocessing",
        ):
            for v in todo:
                spec = VARIANTS[v]
                if spec.get("phase_only"):
                    parts = [feats["phase_butter"]]
                else:
                    parts = [feats[FEATURE_KEY[spec["amp_filter"]]]]
                    if spec["use_phase"]:
                        parts.append(feats["phase_butter"])
                arrays[v][idx] = np.concatenate(parts, axis=1).astype(np.float16)

    for v in todo:
        arrays[v].flush()
        del arrays[v]

    meta["build_seconds"] = round(time.time() - t0, 1)
    save_meta(meta, out_dir / "meta.json")
    tqdm.write(
        f"[cache] done: {n} samples, seq_len={seq_len}, "
        f"variants={todo}, {meta['build_seconds']} s -> {out_dir}"
    )
    return out_dir


def cache_summary(cache_dir: str | Path) -> pd.DataFrame:
    """Return a small table describing every variant in a cache directory."""
    cache_dir = Path(cache_dir)
    with open(cache_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    rows = []
    for name, info in meta["variants"].items():
        rows.append(
            {
                "variant": name,
                "shape": tuple(np.load(cache_dir / info["file"], mmap_mode="r").shape),
                "channels": info["channels"],
                "size_mb": round(
                    (cache_dir / info["file"]).stat().st_size / 2**20, 1
                ),
            }
        )
    return pd.DataFrame(rows)
