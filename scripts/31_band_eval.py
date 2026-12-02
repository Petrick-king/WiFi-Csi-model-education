"""Evaluate band-aware models: per-band, combined, TTA and seed ensemble.

    python scripts/31_band_eval.py

Reads ``results_band/*/result.json`` (produced by ``30_band_models.py``),
merges the two band models on the shared test split and writes ``BAND.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
    predict_logits,
    softmax,
)
from wimans_har.rigor.report import md_table, write_md  # noqa: E402
from wimans_har.utils import configure_threads  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(ROOT / "results_band"))
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--out", default=str(ROOT / "results_band"))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--tta-shifts", nargs="+", type=int, default=[-10, -5, 0, 5, 10])
    return p.parse_args()


def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def predict_probs(model, ds, shifts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probs, y, original order) with optional TTA over time shifts."""
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=128, shuffle=False)
    all_probs = []
    ys = []
    with torch.no_grad():
        for x, y in loader:
            batch = []
            for sh in shifts:
                batch.append(torch.softmax(model(torch.roll(x, sh, dims=1)), dim=1))
            all_probs.append(torch.stack(batch).mean(0).numpy())
            ys.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(ys)


def main():
    args = parse_args()
    configure_threads(args.threads)
    results_dir = Path(args.results)
    out = Path(args.out)
    meta = load_meta_for_run(args.cache)
    labels = np.asarray(meta["labels"])
    runs = sorted(results_dir.glob("*/result.json"))
    if not runs:
        raise SystemExit(f"no runs in {results_dir}")

    # index runs by (seed, band)
    by_seed: dict[int, dict[str, Path]] = {}
    for path in runs:
        r = json.loads(path.read_text(encoding="utf-8"))
        seed = int(r["seed"])
        band = r["data"].get("band") or r["run"].split("__b")[-1].split("__")[0]
        by_seed.setdefault(seed, {})[band] = path.parent

    rows = []
    ensemble: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "2.4": [], "5": []
    }
    for seed, bands in sorted(by_seed.items()):
        if not {"2.4", "5"}.issubset(bands):
            print(f"[band] seed {seed}: missing a band, skip")
            continue
        probs_by_idx: dict[int, np.ndarray] = {}
        y_by_idx: dict[int, int] = {}
        per_band = {}
        for band, run_dir in bands.items():
            result, ckpt = load_run(run_dir)
            model = model_from_ckpt(ckpt)
            mean, std = load_norm(run_dir)
            splits = load_splits(run_dir)
            idx = np.asarray(splits["test"], dtype=np.int64)
            ds = make_dataset(args.cache, result["variant"], idx, meta, mean, std)
            probs, y = predict_probs(model, ds, args.tta_shifts)
            per_band[band] = metrics(y, probs.argmax(1))
            for j, k in enumerate(idx):
                probs_by_idx[int(k)] = probs[j]
                y_by_idx[int(k)] = int(y[j])
            ensemble[band].append((idx, probs))

        order = sorted(probs_by_idx)
        y_all = np.array([y_by_idx[i] for i in order])
        p_all = np.stack([probs_by_idx[i] for i in order])
        rows.append(
            {
                "seed": seed,
                "f1_2.4": per_band["2.4"]["macro_f1"],
                "f1_5": per_band["5"]["macro_f1"],
                "acc_combined": metrics(y_all, p_all.argmax(1))["accuracy"],
                "f1_combined": metrics(y_all, p_all.argmax(1))["macro_f1"],
            }
        )
        print(
            f"[band] seed {seed}: 2.4={per_band['2.4']['macro_f1']:.4f} "
            f"5={per_band['5']['macro_f1']:.4f} "
            f"combined={rows[-1]['f1_combined']:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "band_by_seed.csv", index=False)

    # --- seed ensemble per band ------------------------------------------
    ens_probs: dict[int, np.ndarray] = {}
    ens_y: dict[int, int] = {}
    band_ens: dict[str, dict] = {}
    for band, items in ensemble.items():
        if not items:
            continue
        common = sorted(set(items[0][0].tolist()).intersection(*[set(i.tolist()) for i, _ in items[1:]]))
        if not common:
            continue
        stack = []
        for idx, probs in items:
            pos = {int(k): j for j, k in enumerate(idx)}
            stack.append(np.stack([probs[pos[k]] for k in common]))
        mean_probs = np.mean(stack, axis=0)
        band_ens[band] = metrics(labels[common], mean_probs.argmax(1))
        for j, k in enumerate(common):
            ens_probs[int(k)] = mean_probs[j]
    if ens_probs:
        order = sorted(ens_probs)
        y_ens = labels[order]
        p_ens = np.stack([ens_probs[i] for i in order])
        ens_metrics = metrics(y_ens, p_ens.argmax(1))
    else:
        ens_metrics = {"accuracy": float("nan"), "macro_f1": float("nan")}

    lines = ["# Band-aware модели: 2.4 / 5 ГГц", ""]
    lines.append(
        "Одна 2D-CNN на диапазон. На входе NIC всегда знает канал, поэтому "
        "маршрутизация по диапазону реализуема. TTA — усреднение softmax по "
        f"сдвигам {args.tta_shifts} отсчётов."
    )
    lines.append("")
    lines.append("## По seed'ам")
    lines.append("")
    lines.append(md_table(df.set_index("seed")))
    lines.append("")
    lines.append("## Среднее по seed'ам")
    lines.append("")
    agg = df.drop(columns=["seed"]).agg(["mean", "std"]).T
    lines.append(md_table(agg, 4))
    lines.append("")
    lines.append("## Ансамбль по seed'ам")
    lines.append("")
    if band_ens:
        lines.append(
            md_table(
                pd.DataFrame(
                    [{"band": b, **m} for b, m in band_ens.items()]
                ).set_index("band")
            )
        )
        lines.append("")
    lines.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "accuracy": ens_metrics["accuracy"],
                        "macro_f1": ens_metrics["macro_f1"],
                    }
                ]
            ).set_index(pd.Index(["combined ensemble"]))
        )
    )
    lines.append("")
    lines.append("## Сравнение с mixed-band baseline")
    lines.append("")
    lines.append(
        "Mixed baseline (`amp_butter` + 2D-CNN, 5 seed'ов): **0.4630 ± 0.0231**; "
        "band-aware single: **{:.4f}**; band-aware + TTA + ensemble: "
        "**{:.4f}**.".format(
            df["f1_combined"].mean(), ens_metrics["macro_f1"]
        )
    )
    if "5" in band_ens:
        lines.append("")
        lines.append(
            "**5 GHz deployment mode:** одна 5-ГГц модель даёт **{:.4f}** "
            "(seed mean), ансамбль — **{:.4f}**. Это режим для современных "
            "роутеров, где 5 ГГц доступен; 2.4 ГГц остаётся узким местом "
            "(~0.28) из-за потерь пакетов и помех.".format(
                df["f1_5"].mean(), band_ens["5"]["macro_f1"]
            )
        )
    write_md(out / "BAND.md", lines)

    # --- plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    labels_plot = ["2.4 GHz", "5 GHz", "combined", "combined\nensemble"]
    values = [
        df["f1_2.4"].mean(),
        df["f1_5"].mean(),
        df["f1_combined"].mean(),
        ens_metrics["macro_f1"],
    ]
    if "5" in band_ens:
        labels_plot.insert(3, "5 GHz\nensemble")
        values.insert(3, band_ens["5"]["macro_f1"])
    ax.bar(labels_plot, values, color=["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b"][: len(values)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Band-aware models (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "band_bar.png", dpi=170)
    plt.close(fig)
    print(df.to_string(index=False))
    print(f"[band] ensemble: {ens_metrics}")
    print(f"[band] saved {out / 'BAND.md'}")


if __name__ == "__main__":
    main()
