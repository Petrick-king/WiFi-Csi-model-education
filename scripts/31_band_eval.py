"""Evaluate band-aware models: per-band, combined, TTA and seed ensemble.

    python scripts/31_band_eval.py

Reads ``results_band/*/result.json`` (produced by ``30_band_models.py``),
merges the two band models on the shared test split and writes ``BAND.md``.

Both no-TTA and TTA predictions are evaluated, so the TTA ablation is explicit:
``f1_*`` columns are a single model without TTA, ``f1_*_tta`` add test-time
augmentation, and the ensemble section reports both variants separately.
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
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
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
    p.add_argument(
        "--baseline-f1",
        type=float,
        default=None,
        help="fixed-split mixed baseline macro-F1; default 0.4630 for within_clip",
    )
    p.add_argument("--baseline-std", type=float, default=None)
    p.add_argument(
        "--baseline-results",
        default=None,
        help="directory of fixed-split baseline runs; overrides --baseline-f1/std",
    )
    p.add_argument(
        "--baseline-fixed",
        action="store_true",
        help="baseline was trained on the same fixed split (single-vs-single)",
    )
    p.add_argument(
        "--baseline-label",
        default="mixed baseline (`amp_butter` + 2D-CNN, 5 seed'ов)",
    )
    return p.parse_args()


def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def bootstrap_ci(y, pred, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap CI of macro-F1 over test windows."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    if len(y) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def mean_ci(values, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap CI of the mean over seeds (small n, indicative only)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.percentile(boots, [2.5, 97.5]))


def predict_probs(model, ds, shifts) -> tuple[np.ndarray, np.ndarray]:
    """Return (probs, y) with optional TTA over time shifts."""
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=128, shuffle=False)
    all_probs = []
    ys = []
    shifts = shifts or [0]
    with torch.no_grad():
        for x, y in loader:
            batch = [
                torch.softmax(model(torch.roll(x, sh, dims=1)), dim=1)
                for sh in shifts
            ]
            all_probs.append(torch.stack(batch).mean(0).numpy())
            ys.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(ys)


def ensemble_probs(items, common):
    """Average softmax over runs, aligned on the common test indices."""
    stack = []
    for idx, probs in items:
        pos = {int(k): j for j, k in enumerate(idx)}
        stack.append(np.stack([probs[pos[k]] for k in common]))
    return np.mean(stack, axis=0)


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

    # Validate that all runs belong to one protocol and one preprocessing
    # variant; otherwise "ensemble" and paired deltas are not meaningful.
    protocols = set()
    variants = set()
    by_seed: dict[int, dict[str, Path]] = {}
    for path in runs:
        r = json.loads(path.read_text(encoding="utf-8"))
        protocols.add((r["split"]["mode"], int(r["split"]["seed"])))
        variants.add(r["variant"])
        seed = int(r["seed"])
        band = r["data"].get("band") or r["run"].split("__b")[-1].split("__")[0]
        by_seed.setdefault(seed, {})[band] = path.parent
    if len(protocols) != 1:
        raise SystemExit(f"mixed split protocols in {results_dir}: {sorted(protocols)}")
    if len(variants) != 1:
        raise SystemExit(f"mixed variants in {results_dir}: {sorted(variants)}")
    split_mode, split_seed = next(iter(protocols))

    if args.baseline_results:
        baseline_runs = sorted(Path(args.baseline_results).glob("*/result.json"))
        if not baseline_runs:
            raise SystemExit(f"no baseline runs in {args.baseline_results}")
        baseline_by_seed: dict[int, float] = {}
        for p in baseline_runs:
            br = json.loads(p.read_text(encoding="utf-8"))
            baseline_by_seed[int(br["seed"])] = float(br["test"]["macro_f1"])
        vals = list(baseline_by_seed.values())
        args.baseline_f1 = float(np.mean(vals))
        args.baseline_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        args.baseline_fixed = True
        args.baseline_label = (
            f"mixed baseline (`amp_butter` + 2D-CNN, {len(vals)} seed'ов)"
        )
        # Optional ensemble-vs-ensemble comparison from ENSEMBLE.md.
        baseline_ens_f1 = None
        ens_md = Path(args.baseline_results) / "ENSEMBLE.md"
        if ens_md.exists():
            for line in ens_md.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("| tta |"):
                    cells = [c.strip() for c in line.strip().strip("|").split("|")]
                    try:
                        baseline_ens_f1 = float(cells[2])
                    except (IndexError, ValueError):
                        pass
        print(
            f"[band] baseline: {len(vals)} runs, "
            f"macro-F1 {args.baseline_f1:.4f} ± {args.baseline_std:.4f}"
            + (
                f"; ensemble TTA {baseline_ens_f1:.4f}"
                if baseline_ens_f1 is not None
                else ""
            )
        )
    else:
        baseline_ens_f1 = None

    rows = []
    ensemble: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {
        "plain": {"2.4": [], "5": []},
        "tta": {"2.4": [], "5": []},
    }
    for seed, bands in sorted(by_seed.items()):
        if not {"2.4", "5"}.issubset(bands):
            print(f"[band] seed {seed}: missing a band, skip")
            continue
        per_mode: dict[str, dict[int, np.ndarray]] = {"plain": {}, "tta": {}}
        y_by_idx: dict[int, int] = {}
        per_band = {}
        for band, run_dir in bands.items():
            result, ckpt = load_run(run_dir)
            model = model_from_ckpt(ckpt)
            mean, std = load_norm(run_dir)
            splits = load_splits(run_dir)
            idx = np.asarray(splits["test"], dtype=np.int64)
            ds = make_dataset(args.cache, result["variant"], idx, meta, mean, std)

            for mode, shifts in (("plain", [0]), ("tta", args.tta_shifts)):
                probs, y = predict_probs(model, ds, shifts)
                per_band[(mode, band)] = metrics(y, probs.argmax(1))
                for j, k in enumerate(idx):
                    per_mode[mode][int(k)] = probs[j]
                    y_by_idx[int(k)] = int(y[j])
                ensemble[mode][band].append((idx, probs))

        row = {"seed": seed}
        for mode in ("plain", "tta"):
            order = sorted(per_mode[mode])
            y_all = np.array([y_by_idx[i] for i in order])
            p_all = np.stack([per_mode[mode][i] for i in order])
            suffix = "" if mode == "plain" else "_tta"
            row[f"f1_2.4{suffix}"] = per_band[(mode, "2.4")]["macro_f1"]
            row[f"f1_5{suffix}"] = per_band[(mode, "5")]["macro_f1"]
            row[f"acc_combined{suffix}"] = metrics(y_all, p_all.argmax(1))["accuracy"]
            row[f"f1_combined{suffix}"] = metrics(y_all, p_all.argmax(1))["macro_f1"]
        rows.append(row)
        print(
            f"[band] seed {seed}: 2.4={row['f1_2.4']:.4f} "
            f"5={row['f1_5']:.4f} combined={row['f1_combined']:.4f} | "
            f"TTA 5={row['f1_5_tta']:.4f} combined={row['f1_combined_tta']:.4f}"
        )

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "band_by_seed.csv", index=False)

    # --- seed ensemble per band and per TTA mode --------------------------
    band_ens: dict[str, dict[str, dict]] = {"plain": {}, "tta": {}}
    ens_metrics: dict[str, dict] = {}
    ens_ci: dict[str, tuple[float, float]] = {}
    for mode in ("plain", "tta"):
        ens_probs: dict[int, np.ndarray] = {}
        for band in ("2.4", "5"):
            items = ensemble[mode][band]
            if not items:
                continue
            common = sorted(
                set(items[0][0].tolist()).intersection(
                    *[set(i.tolist()) for i, _ in items[1:]]
                )
            )
            if not common:
                continue
            mean_probs = ensemble_probs(items, common)
            band_ens[mode][band] = metrics(labels[common], mean_probs.argmax(1))
            ens_probs.update({int(k): p for k, p in zip(common, mean_probs)})

        if ens_probs:
            order = sorted(ens_probs)
            y_ens = labels[order]
            mean_probs = np.stack([ens_probs[i] for i in order])
            m = metrics(y_ens, mean_probs.argmax(1))
            m["ci_low"], m["ci_high"] = bootstrap_ci(y_ens, mean_probs.argmax(1))
            m["n_test"] = len(order)
            ens_metrics[mode] = m
            ens_ci[mode] = (m["ci_low"], m["ci_high"])
        else:
            ens_metrics[mode] = {
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "n_test": 0,
            }

    lines = ["# Band-aware модели: 2.4 / 5 ГГц", ""]
    lines.append(
        "Одна 2D-CNN на диапазон. На входе NIC всегда знает канал, поэтому "
        "маршрутизация по диапазону реализуема. TTA — усреднение softmax по "
        f"сдвигам {args.tta_shifts} отсчётов; колонки без `_tta` — без TTA."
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
    weak = df.loc[df["f1_2.4"] < 0.22, "seed"].tolist()
    if weak:
        lines.append(
            f"**Нестабильный seed.** 2.4 ГГц: seed {weak} дал macro-F1 < 0.22 "
            "(модель недообучилась). Мы не выбрасываем его из среднего и "
            "ансамбля, чтобы не подгонять результат; разброс 2.4 ГГц поэтому "
            "большой, и этот режим нельзя считать надёжным."
        )
        lines.append("")
    ci_5 = mean_ci(df["f1_5"])
    ci_comb = mean_ci(df["f1_combined"])
    lines.append(
        "95 % bootstrap CI среднего по seed'ам: 5 ГГц "
        f"[{ci_5[0]:.4f}, {ci_5[1]:.4f}], combined "
        f"[{ci_comb[0]:.4f}, {ci_comb[1]:.4f}]. При n={len(df)} это "
        "индикативная оценка, а не замена p-value."
    )
    lines.append("")
    lines.append("## Ансамбль по seed'ам")
    lines.append("")
    for mode, title in (("plain", "без TTA"), ("tta", "с TTA")):
        if band_ens[mode]:
            lines.append(f"**{title}**")
            lines.append("")
            lines.append(
                md_table(
                    pd.DataFrame(
                        [{"band": b, **m} for b, m in band_ens[mode].items()]
                    ).set_index("band")
                )
            )
            lines.append("")
    lines.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "mode": mode,
                        "accuracy": m["accuracy"],
                        "macro_f1": m["macro_f1"],
                        "ci_low": m["ci_low"],
                        "ci_high": m["ci_high"],
                        "n_test": m["n_test"],
                    }
                    for mode, m in ens_metrics.items()
                ]
            ).set_index("mode")
        )
    )
    lines.append("")
    lines.append("## Сравнение с mixed-band baseline")
    lines.append("")
    baseline_f1 = args.baseline_f1
    baseline_std = args.baseline_std
    if baseline_f1 is None and split_mode == "within_clip":
        baseline_f1, baseline_std = 0.4630, 0.0231
    if baseline_f1 is None:
        baseline_text = (
            f"{args.baseline_label}: см. `results_fixed_{split_mode}/STATS.md`"
        )
    else:
        std = f" ± {baseline_std:.4f}" if baseline_std is not None else ""
        baseline_text = f"{args.baseline_label}: **{baseline_f1:.4f}{std}**"
    lines.append(
        f"{baseline_text}; band-aware single (no TTA): "
        f"**{df['f1_combined'].mean():.4f}**; single + TTA: "
        f"**{df['f1_combined_tta'].mean():.4f}**; ensemble (no TTA): "
        f"**{ens_metrics['plain']['macro_f1']:.4f}**; ensemble + TTA: "
        f"**{ens_metrics['tta']['macro_f1']:.4f}**."
    )
    if baseline_ens_f1 is not None:
        lines.append("")
        lines.append(
            f"**Ансамбль vs ансамбль.** Baseline + TTA: **{baseline_ens_f1:.4f}**; "
            f"band-aware + TTA: **{ens_metrics['tta']['macro_f1']:.4f}**; "
            f"Δ = **{ens_metrics['tta']['macro_f1'] - baseline_ens_f1:+.4f}**."
        )
    lines.append("")
    if split_mode == "within_clip":
        if args.baseline_fixed:
            lines.append(
                "**Протокол.** Baseline обучен на том же фиксированном split "
                f"(`split_seed={split_seed}`), поэтому сравнение корректно: "
                "single-vs-single и ensemble-vs-ensemble (см. "
                "`results_fixed_clip/ENSEMBLE.md`)."
            )
        else:
            lines.append(
                "**Протокол.** Число 0.4630 — это 5 seed'ов с *разными* split'ами; "
                f"band-aware использует один фиксированный split (`split_seed={split_seed}`). "
                "На том же split seed 39 mixed baseline = 0.4950. Для честного "
                "сравнения используйте fixed-split baseline из `results_fixed_clip`."
            )
    else:
        lines.append(
            "**Протокол.** Band-aware обучен на строгом session-split "
            f"(`within`, `split_seed={split_seed}`). Baseline для этого же "
            "split — `results_fixed_within/STATS.md`; числа несопоставимы с "
            "clip-level результатами."
        )
    lines.append("")
    if args.baseline_results:
        paired = df.set_index("seed")["f1_combined"].copy()
        paired = paired[paired.index.isin(baseline_by_seed.keys())]
        base = np.array([baseline_by_seed[int(s)] for s in paired.index])
        if len(paired) >= 6:
            deltas = paired.to_numpy() - base
            stat, p_value = wilcoxon(deltas)
            lines.append(
                f"**Парный тест (same seed, no TTA).** n={len(deltas)}, "
                f"ΔF1 = {deltas.mean():+.4f} ± {deltas.std(ddof=1):.4f}, "
                f"Wilcoxon p={p_value:.4f}. Это честное сравнение "
                "single-vs-single на одном split; TTA/ensemble показаны выше."
            )
            lines.append("")
    lines.append(
        "**5 GHz deployment mode:** одна 5-ГГц модель без TTA даёт "
        f"**{df['f1_5'].mean():.4f}**, с TTA — **{df['f1_5_tta'].mean():.4f}**, "
        f"ансамбль без TTA — **{band_ens['plain'].get('5', {}).get('macro_f1', float('nan')):.4f}**, "
        f"ансамбль + TTA — **{band_ens['tta'].get('5', {}).get('macro_f1', float('nan')):.4f}**. "
        "Это режим для современных роутеров, где 5 ГГц доступен; 2.4 ГГц "
        "остаётся узким местом из-за потерь пакетов и помех."
    )
    write_md(out / "BAND.md", lines)

    # --- plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    labels_plot = ["2.4 GHz", "5 GHz", "combined", "combined\n+TTA", "combined\nens+TTA"]
    values = [
        df["f1_2.4"].mean(),
        df["f1_5"].mean(),
        df["f1_combined"].mean(),
        df["f1_combined_tta"].mean(),
        ens_metrics["tta"]["macro_f1"],
    ]
    if "5" in band_ens["plain"]:
        labels_plot.insert(3, "5 GHz\nensemble")
        values.insert(3, band_ens["plain"]["5"]["macro_f1"])
    ax.bar(
        labels_plot,
        values,
        color=["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"][
            : len(values)
        ],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Band-aware models (mean over seeds; TTA/ensemble marked)")
    fig.tight_layout()
    fig.savefig(out / "band_bar.png", dpi=170)
    plt.close(fig)
    print(df.to_string(index=False))
    print(f"[band] ensemble plain: {ens_metrics['plain']}")
    print(f"[band] ensemble TTA:   {ens_metrics['tta']}")
    print(f"[band] saved {out / 'BAND.md'}")


if __name__ == "__main__":
    main()
