"""Aggregate multi-seed runs: mean ± std, bootstrap CIs, paired deltas.

    python scripts/11_stats.py --results results_seeds

Writes ``STATS.md``, ``stats.csv`` and two figures into the results folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wimans_har.rigor.common import load_run, summarize_run  # noqa: E402
from wimans_har.rigor.stats import bootstrap_ci, paired_difference  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", nargs="+", default=[str(ROOT / "results_seeds")])
    p.add_argument("--out", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    return p.parse_args()


def collect(dirs: list[Path], n_boot: int) -> pd.DataFrame:
    rows, seen = [], set()
    for base in dirs:
        for run_dir in sorted(base.glob("*/result.json")):
            run_dir = run_dir.parent
            row = summarize_run(run_dir)
            if row["run"] in seen:
                continue
            seen.add(row["run"])
            pred_path = run_dir / "predictions.npz"
            if pred_path.exists():
                pred = np.load(pred_path)
                lo, hi = bootstrap_ci(
                    pred["y_true"], pred["y_pred"], n_boot=n_boot
                )
                row["ci_low"], row["ci_high"] = lo, hi
            else:
                row["ci_low"] = row["ci_high"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def fmt(value: float, digits: int = 4) -> str:
    return "" if pd.isna(value) else f"{value:.{digits}f}"


def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
        else:
            df[c] = df[c].astype(str)
    header = "| " + " | ".join([str(df.index.name or "")] + list(df.columns)) + " |"
    sep = "| " + " | ".join(["---"] * (len(df.columns) + 1)) + " |"
    body = [
        "| " + " | ".join([str(i)] + list(r)) + " |"
        for i, r in zip(df.index, df.values)
    ]
    return "\n".join([header, sep] + body)


def main():
    args = parse_args()
    dirs = [Path(p) for p in args.results]
    out = Path(args.out) if args.out else dirs[0]
    out.mkdir(parents=True, exist_ok=True)

    df = collect(dirs, args.n_boot)
    if df.empty:
        print("[stats] no runs found")
        return
    df.to_csv(out / "stats.csv", index=False)

    # --- mean ± std over seeds --------------------------------------------
    agg = (
        df.groupby(["variant", "model"])
        .agg(
            seeds=("seed", "nunique"),
            f1_mean=("macro_f1", "mean"),
            f1_std=("macro_f1", "std"),
            f1_min=("macro_f1", "min"),
            f1_max=("macro_f1", "max"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            latency_ms=("latency_ms", "mean"),
            params=("params", "max"),
        )
        .reset_index()
        .sort_values("f1_mean", ascending=False)
    )
    agg["f1_std"] = agg["f1_std"].fillna(0.0)
    agg["acc_std"] = agg["acc_std"].fillna(0.0)
    agg.to_csv(out / "stats_agg.csv", index=False)

    # --- paired deltas ----------------------------------------------------
    def values(variant: str, model: str) -> dict[int, float]:
        sub = df[(df["variant"] == variant) & (df["model"] == model)]
        return dict(zip(sub["seed"].astype(int), sub["macro_f1"]))

    comparisons = []
    for model in sorted(df["model"].unique()):
        base = values("amp_butter", model)
        for other in ["amp_phase", "amp_wavelet"]:
            cur = values(other, model)
            common = sorted(set(base) & set(cur))
            if not common:
                continue
            diff = paired_difference(
                [cur[s] for s in common], [base[s] for s in common]
            )
            comparisons.append(
                {
                    "model": model,
                    "comparison": f"{other} - amp_butter",
                    **diff,
                }
            )
        po = values("phase_only", model)
        if po:
            common = sorted(set(base) & set(po))
            if common:
                diff = paired_difference(
                    [po[s] for s in common], [base[s] for s in common]
                )
                comparisons.append(
                    {
                        "model": model,
                        "comparison": "phase_only - amp_butter",
                        **diff,
                    }
                )
    comp_df = pd.DataFrame(comparisons)

    # --- text report ------------------------------------------------------
    lines = ["# Многосидовые результаты", ""]
    lines.append(
        f"Конфигураций: **{len(agg)}**, суммарно запусков: **{len(df)}**, "
        f"seed'ов: **{sorted(df['seed'].unique().tolist())}**."
    )
    lines.append("")
    lines.append("## Среднее ± стандартное отклонение по seed'ам")
    lines.append("")
    table = agg.copy()
    table["macro-F1"] = table.apply(
        lambda r: f"{r.f1_mean:.4f} ± {r.f1_std:.4f}", axis=1
    )
    table["accuracy"] = table.apply(
        lambda r: f"{r.acc_mean:.4f} ± {r.acc_std:.4f}", axis=1
    )
    show = table[
        ["variant", "model", "seeds", "macro-F1", "accuracy", "latency_ms", "params"]
    ].rename(columns={"variant": "предобработка", "model": "модель"})
    lines.append(md_table(show.set_index("предобработка")))
    lines.append("")

    lines.append("## 95 % bootstrap-интервалы macro-F1 по seed'ам")
    lines.append("")
    detailed = df[
        ["variant", "model", "seed", "macro_f1", "ci_low", "ci_high", "accuracy"]
    ].sort_values(["variant", "model", "seed"])
    lines.append(md_table(detailed.set_index("variant")))
    lines.append("")
    lines.append(
        "Bootstrap-интервал показывает неопределённость **внутри одного** "
        "тестового набора (535 окон), а std — разброс **между** обучениями. "
        "Это две разные составляющие неопределённости."
    )
    lines.append("")

    if not comp_df.empty:
        lines.append("## Парные разности по seed'ам")
        lines.append("")
        comp_show = comp_df[
            ["model", "comparison", "mean", "std", "min", "max", "n", "differences"]
        ].copy()
        comp_show["differences"] = comp_show["differences"].map(
            lambda x: ", ".join(f"{v:+.4f}" for v in x)
        )
        comp_show = comp_show.rename(
            columns={
                "model": "модель",
                "comparison": "сравнение",
                "mean": "среднее Δ",
                "std": "std Δ",
            }
        )
        lines.append(md_table(comp_show.set_index("модель"), ".4f"))
        lines.append("")
        lines.append(
            "При трёх seed'ах парный тест Уилкоксона не имеет достаточной "
            "мощности (минимально достижимый p ≈ 0.25), поэтому здесь "
            "приводятся размер эффекта и его разброс, а не p-value. "
            "Для значимости нужно ≥ 6–8 seed'ов; это зафиксировано как "
            "ограничение."
        )
        lines.append("")

    lines.append("## Как читать")
    lines.append("")
    lines.append(
        "* `f1_mean ± f1_std` — главный результат: устойчивость метода к "
        "случайной инициализации и порядку данных."
    )
    lines.append(
        "* Если std сравним с разницей между вариантами, различие нельзя "
        "считать надёжным."
    )
    lines.append(
        "* Парная разность считается по одним и тем же seed'ам, поэтому она "
        "точнее, чем сравнение независимых средних."
    )
    (out / "STATS.md").write_text("\n".join(lines), encoding="utf-8")

    # --- figures ----------------------------------------------------------
    order = (
        agg.assign(key=agg["variant"] + " / " + agg["model"])
        .sort_values("f1_mean", ascending=False)["key"]
        .tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = []
    for key in order:
        variant, model = key.split(" / ")
        sub = df[(df["variant"] == variant) & (df["model"] == model)]
        data.append(sub["macro_f1"].values)
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Multi-seed macro-F1 (box = seeds, line = mean)")
    fig.tight_layout()
    fig.savefig(out / "seed_boxplot.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    colors = {"cnn1d": "#1f77b4", "cnn2d": "#2ca02c", "cnn_lstm": "#d62728", "tcn": "#9467bd"}
    variants = [v for v in ["amp_butter", "amp_phase", "phase_only", "amp_wavelet"] if v in set(df["variant"])]
    width = 0.8 / max(len(df["model"].unique()), 1)
    x = np.arange(len(variants))
    for k, model in enumerate(sorted(df["model"].unique())):
        means, stds = [], []
        for v in variants:
            sub = df[(df["variant"] == v) & (df["model"] == model)]
            means.append(sub["macro_f1"].mean() if len(sub) else np.nan)
            stds.append(sub["macro_f1"].std() if len(sub) > 1 else 0.0)
        ax.bar(
            x + k * width - 0.4 + width / 2,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=model,
            color=colors.get(model),
        )
    ax.set_xticks(x, variants, rotation=15)
    ax.set_ylabel("macro-F1 (mean ± std)")
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_title("Preprocessing effect across seeds")
    fig.tight_layout()
    fig.savefig(out / "seed_bars.png", dpi=170)
    plt.close(fig)

    print(f"[stats] {len(df)} runs -> {out / 'STATS.md'}")
    print(agg[["variant", "model", "f1_mean", "f1_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
