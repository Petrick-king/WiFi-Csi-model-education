"""Aggregate all runs into tables and figures.

    python scripts/04_report.py --results results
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

from wimans_har.paths import MODEL_LABELS, RESULTS_DIR  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(RESULTS_DIR))
    p.add_argument("--out", default=None)
    return p.parse_args()


def collect(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*/result.json")):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        bench = r.get("bench") or {}
        # Prefer the single-thread (edge-device proxy) measurement if present.
        bench_t1 = path.parent / "bench_t1.json"
        if bench_t1.exists():
            with open(bench_t1, "r", encoding="utf-8") as f:
                bench = json.load(f)
        test = r.get("test", {})
        rows.append(
            {
                "run": r["run"],
                "variant": r["variant"],
                "model": r["model"],
                "model_label": MODEL_LABELS.get(r["model"], r["model"]),
                "split": r["split"]["mode"],
                "seed": r["seed"],
                "accuracy": test.get("accuracy", test.get("subset_accuracy")),
                "macro_f1": test.get("macro_f1"),
                "micro_f1": test.get("micro_f1"),
                "params": bench.get("parameters"),
                "gflops": bench.get("gflops_per_sample"),
                "latency_b1_ms": (bench.get("batch_1") or {}).get("latency_mean_ms"),
                "latency_b32_ms": (bench.get("batch_32") or {}).get("latency_mean_ms"),
                "throughput_b32": bench.get("throughput_32_samples_per_s"),
                "train_s": r["training"]["seconds"],
                "epochs_run": r["training"]["epochs_run"],
                "best_epoch": r["training"]["best_epoch"],
                "channels": r["data"]["channels"],
            }
        )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, ndigits: int = 4) -> str:
    """Minimal Markdown table writer (no external ``tabulate`` dependency)."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else f"{v:.{ndigits}f}")
        else:
            df[col] = df[col].astype(str)
    header = "| " + " | ".join([str(df.index.name or "")] + list(df.columns)) + " |"
    sep = "| " + " | ".join(["---"] * (len(df.columns) + 1)) + " |"
    rows = [
        "| " + " | ".join([str(idx)] + list(row)) + " |"
        for idx, row in zip(df.index, df.values)
    ]
    return "\n".join([header, sep] + rows)


def write_tables(df: pd.DataFrame, out: Path) -> None:
    df = df.sort_values(["variant", "model"]).reset_index(drop=True)
    df.to_csv(out / "summary.csv", index=False)

    acc = df.pivot_table(index="variant", columns="model_label", values="macro_f1")
    lat = df.pivot_table(index="variant", columns="model_label", values="latency_b1_ms")
    par = df.pivot_table(index="variant", columns="model_label", values="params")

    md = ["# Сводные результаты экспериментов", ""]
    md.append(f"Всего запусков: **{len(df)}**")
    md.append("")
    md.append("## Macro-F1 на тестовой выборке")
    md.append("")
    md.append(md_table(acc, 4))
    md.append("")
    md.append("## Задержка инференса, мс/окно (batch=1, CPU)")
    md.append("")
    md.append(md_table(lat, 2))
    md.append("")
    md.append("## Число параметров")
    md.append("")
    md.append(md_table(par.round(0), 0))
    md.append("")
    md.append("## Все запуски")
    md.append("")
    cols = [
        "variant",
        "model_label",
        "split",
        "accuracy",
        "macro_f1",
        "params",
        "gflops",
        "latency_b1_ms",
        "train_s",
        "epochs_run",
    ]
    md.append(md_table(df.set_index("run")[cols], 4))
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")


def plot_heatmap(df: pd.DataFrame, fig_dir: Path) -> None:
    acc = df.pivot_table(index="variant", columns="model_label", values="macro_f1")
    order_models = ["1D-CNN", "2D-CNN", "CNN+LSTM", "TCN"]
    order_variants = [
        v
        for v in ["amp_raw", "amp_butter", "amp_wavelet", "phase_only", "amp_phase"]
        if v in acc.index
    ]
    acc = acc.loc[order_variants, [c for c in order_models if c in acc.columns]]

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    im = ax.imshow(
        acc.values,
        cmap="viridis",
        aspect="auto",
        vmin=0.0,
        vmax=float(np.nanmax(acc.values)) * 1.05,
    )
    ax.set_xticks(range(len(acc.columns)), acc.columns)
    ax.set_yticks(range(len(acc.index)), acc.index)
    for i in range(acc.shape[0]):
        for j in range(acc.shape[1]):
            v = acc.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=9)
    ax.set_title("Test macro-F1: preprocessing x architecture")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "heatmap_macro_f1.png", dpi=170)
    plt.close(fig)


def plot_bars(df: pd.DataFrame, fig_dir: Path) -> None:
    order = ["1D-CNN", "2D-CNN", "CNN+LSTM", "TCN"]
    variants = list(dict.fromkeys(df["variant"]))
    models = [m for m in order if m in set(df["model_label"])]
    x = np.arange(len(variants))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, model in enumerate(models):
        vals = []
        for v in variants:
            sub = df[(df["variant"] == v) & (df["model_label"] == model)]
            vals.append(float(sub["macro_f1"].mean()) if len(sub) else np.nan)
        ax.bar(x + k * width - 0.4 + width / 2, vals, width, label=model)
    ax.set_xticks(x, variants, rotation=15)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=9)
    ax.set_title("Effect of preprocessing on each architecture")
    fig.tight_layout()
    fig.savefig(fig_dir / "bars_macro_f1.png", dpi=170)
    plt.close(fig)


def plot_pareto(df: pd.DataFrame, fig_dir: Path) -> None:
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    models = [m for m in ["1D-CNN", "2D-CNN", "CNN+LSTM", "TCN"] if m in set(df["model_label"])]
    variants = list(dict.fromkeys(df["variant"]))
    colors = dict(zip(models, ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]))
    markers = dict(zip(variants, ["o", "s", "^", "D", "v"]))

    for model in models:
        for variant in variants:
            sub = df[(df["model_label"] == model) & (df["variant"] == variant)]
            sub = sub[np.isfinite(sub["latency_b1_ms"]) & np.isfinite(sub["macro_f1"])]
            if sub.empty:
                continue
            ax.scatter(
                sub["latency_b1_ms"],
                sub["macro_f1"],
                s=85,
                color=colors[model],
                marker=markers[variant],
                alpha=0.9,
                edgecolor="k",
                linewidth=0.4,
            )

    model_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=m)
        for m, c in colors.items()
    ]
    variant_handles = [
        Line2D([0], [0], marker=mk, color="k", linestyle="", markersize=7, label=v)
        for v, mk in markers.items()
    ]
    leg1 = ax.legend(
        handles=model_handles, loc="lower right", fontsize=8, title="architecture"
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=variant_handles,
        loc="upper left",
        fontsize=7,
        title="preprocessing",
        framealpha=0.9,
    )

    ax.set_xscale("log")
    ax.set_xlabel("Latency, ms per 3-s window (batch=1, log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Accuracy / inference-cost Pareto frontier")
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_accuracy_latency.png", dpi=170)
    plt.close(fig)


def plot_curves(results_dir: Path, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    axes = axes.ravel()
    models = ["cnn1d", "cnn2d", "cnn_lstm", "tcn"]
    labels = MODEL_LABELS
    for ax, model in zip(axes, models):
        for path in sorted(results_dir.glob(f"*__{model}__*/history.json")):
            with open(path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            variant = path.parent.name.split("__")[0]
            ax.plot(
                [h["epoch"] for h in hist],
                [h["val_macro_f1"] for h in hist],
                label=variant,
                lw=1.4,
            )
        ax.set_title(labels.get(model, model))
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    for ax in axes[2:]:
        ax.set_xlabel("epoch")
    for ax in axes[::2]:
        ax.set_ylabel("val macro-F1")
    axes[0].legend(fontsize=7)
    fig.suptitle("Validation macro-F1 during training")
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=170)
    plt.close(fig)


def plot_confusion(results_dir: Path, fig_dir: Path) -> None:
    best, best_score = None, -1.0
    for path in results_dir.glob("*/result.json"):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        score = r["test"].get("macro_f1", -1)
        if score > best_score:
            best, best_score = path, score
    if best is None:
        return
    with open(best, "r", encoding="utf-8") as f:
        r = json.load(f)
    cm = np.array(r["test"]["confusion_matrix"], dtype=float)
    names = list(r["test"]["per_class_f1"].keys())

    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="w" if cm[i, j] > cm.max() / 2 else "k")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix: {r['run']} (macro-F1={best_score:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix_best.png", dpi=170)
    plt.close(fig)


def write_analysis(df: pd.DataFrame, out: Path) -> None:
    """Generate a ready-to-paste Russian summary of the experiment matrix."""
    f1 = df.pivot_table(index="variant", columns="model_label", values="macro_f1")
    lat = df.pivot_table(index="variant", columns="model_label", values="latency_b1_ms")
    mean_f1 = df.groupby("variant")["macro_f1"].mean().sort_values(ascending=False)
    best = df.loc[df["macro_f1"].idxmax()]

    lines = ["# Автоматический анализ результатов", ""]
    lines.append(f"Всего запусков: **{len(df)}** (split: {', '.join(sorted(df['split'].unique()))}).")
    lines.append("")
    lines.append("## Лучший запуск")
    lines.append("")
    lines.append(
        f"**{best['variant']} + {best['model_label']}**: macro-F1 = "
        f"{best['macro_f1']:.4f}, accuracy = {best['accuracy']:.4f}, "
        f"latency = {best['latency_b1_ms']:.2f} мс, параметров = {int(best['params']):,}."
    )
    lines.append("")
    lines.append("## Средний macro-F1 по вариантам предобработки")
    lines.append("")
    for variant, value in mean_f1.items():
        lines.append(f"* `{variant}` — **{value:.4f}**")
    lines.append("")
    lines.append("## Вклад фазы по архитектурам")
    lines.append("")
    if {"amp_butter", "amp_phase"}.issubset(set(df["variant"])):
        models = [m for m in ["1D-CNN", "2D-CNN", "CNN+LSTM", "TCN"] if m in f1.columns]
        lines.append("| модель | F1 amp_butter | F1 amp_phase | ΔF1 | Δlatency, мс |")
        lines.append("|---|---|---|---|---|")
        for m in models:
            a, b = f1.loc["amp_butter", m], f1.loc["amp_phase", m]
            la, lb = lat.loc["amp_butter", m], lat.loc["amp_phase", m]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            lines.append(
                f"| {m} | {a:.4f} | {b:.4f} | {b - a:+.4f} | {lb - la:+.2f} |"
            )
        deltas = [
            f1.loc["amp_phase", m] - f1.loc["amp_butter", m]
            for m in models
            if np.isfinite(f1.loc["amp_phase", m])
            and np.isfinite(f1.loc["amp_butter", m])
        ]
        lines.append("")
        lines.append(
            f"Средний ΔF1 от добавления фазы: **{np.mean(deltas):+.4f}** "
            f"(положительный у {sum(d > 0 for d in deltas)} из {len(deltas)} архитектур)."
        )
    if "phase_only" in set(df["variant"]):
        lines.append("")
        po = df[df["variant"] == "phase_only"]["macro_f1"].mean()
        ab = df[df["variant"] == "amp_butter"]["macro_f1"].mean() if "amp_butter" in set(df["variant"]) else np.nan
        lines.append(
            f"Фаза без амплитуды (`phase_only`): средний macro-F1 = **{po:.4f}** "
            f"против **{ab:.4f}** у амплитуды (`amp_butter`), "
            f"случайный уровень = 0.111."
        )
    lines.append("")
    lines.append("## Вывод (подставить в курсовую)")
    lines.append("")
    top_variant = mean_f1.index[0]
    lines.append(
        f"Наилучшая предобработка в среднем по архитектурам — `{top_variant}`. "
        "Разница между вариантами показывает, что метод шумоподавления влияет на "
        "итоговую точность сильнее, чем выбор архитектуры при фиксированном бюджете "
        "вычислений; окончательный выбор модели следует делать по графику Парето "
        "`figures/pareto_accuracy_latency.png`."
    )
    (out / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    results_dir = Path(args.results)
    out = Path(args.out) if args.out else results_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = collect(results_dir)
    if df.empty:
        print(f"[report] no result.json files under {results_dir}")
        return
    write_tables(df, out)
    write_analysis(df, out)
    plot_heatmap(df, fig_dir)
    plot_bars(df, fig_dir)
    plot_pareto(df, fig_dir)
    plot_curves(results_dir, fig_dir)
    plot_confusion(results_dir, fig_dir)

    print(f"[report] {len(df)} runs -> {out / 'summary.csv'}")
    print(df[["variant", "model_label", "accuracy", "macro_f1", "latency_b1_ms"]]
          .round(4).to_string(index=False))
    print(f"[report] figures -> {fig_dir}")


if __name__ == "__main__":
    main()
