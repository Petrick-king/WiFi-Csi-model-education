"""Evaluate trained models under simulated packet loss, noise and channel
failures.  No retraining — the test windows are corrupted at inference time.

    python scripts/12_robustness.py

Writes ``results_robustness/robustness.csv``, ``ROBUSTNESS.md`` and figures.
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
import torch  # noqa: E402

from wimans_har.metrics import compute_metrics  # noqa: E402
from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
    predict_logits,
)
from wimans_har.rigor.corruptions import APPLY_LEVELS, apply_corruption  # noqa: E402
from wimans_har.utils import configure_threads  # noqa: E402

DEFAULT_RUNS = [
    "amp_raw__cnn2d__within_clip__s39",
    "amp_butter__cnn2d__within_clip__s39",
    "amp_wavelet__cnn2d__within_clip__s39",
    "amp_phase__cnn2d__within_clip__s39",
    "phase_only__cnn2d__within_clip__s39",
]


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
        else:
            df[c] = df[c].astype(str)
    header = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    sep = "| " + " | ".join(["---"] * (len(df.columns) + 1)) + " |"
    body = [
        "| " + " | ".join([str(i)] + list(r)) + " |"
        for i, r in zip(df.index, df.values)
    ]
    return "\n".join([header, sep] + body)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--out", default=str(ROOT / "results_robustness"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    configure_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    meta = load_meta_for_run(args.cache)
    class_names = meta["class_names"]

    rows = []
    for name in args.runs:
        run_dir = Path(args.results) / name
        if not (run_dir / "result.json").exists():
            print(f"[robustness] skip missing {run_dir}")
            continue
        result, ckpt = load_run(run_dir)
        model = model_from_ckpt(ckpt)
        mean, std = load_norm(run_dir)
        splits = load_splits(run_dir)
        test_idx = np.asarray(splits["test"], dtype=np.int64)
        ds = make_dataset(
            args.cache, result["variant"], test_idx, meta, mean, std
        )
        print(f"[robustness] {name}: {len(ds)} test windows")

        for kind, levels in APPLY_LEVELS.items():
            for level in levels:
                def transform(x, kind=kind, level=level):
                    arr = x.numpy()
                    arr = np.stack(
                        [
                            apply_corruption(arr[i], kind, level, rng)
                            for i in range(arr.shape[0])
                        ]
                    )
                    return torch.from_numpy(arr.astype(np.float32))

                logits, y_true = predict_logits(
                    model,
                    ds,
                    batch_size=args.batch_size,
                    transform=None if level == 0 else transform,
                )
                y_pred = logits.argmax(axis=1)
                metrics = compute_metrics(
                    y_true, y_pred, task="single", class_names=class_names
                )
                rows.append(
                    {
                        "run": name,
                        "variant": result["variant"],
                        "model": result["model"],
                        "corruption": kind,
                        "level": level,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                    }
                )
                print(
                    f"  {kind:16s} level={level:.2f} "
                    f"acc={metrics['accuracy']:.3f} f1={metrics['macro_f1']:.3f}"
                )

    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness.csv", index=False)

    # --- summary table ----------------------------------------------------
    lines = ["# Робастность к искажениям канала", ""]
    lines.append(
        "Обученные модели не переобучались: тестовые окна портятся на этапе "
        "инференса. Уровни: доля потерянных пакетов, σ шума в единицах "
        "стандартного отклонения канала, доля отказавших каналов."
    )
    lines.append("")
    for kind in APPLY_LEVELS:
        sub = df[df["corruption"] == kind]
        if sub.empty:
            continue
        pivot = sub.pivot_table(
            index="variant", columns="level", values="macro_f1"
        )
        lines.append(f"## {kind}")
        lines.append("")
        lines.append(md_table(pivot))
        lines.append("")
        clean = sub[sub["level"] == 0].set_index("variant")["macro_f1"]
        worst = sub[sub["level"] == max(APPLY_LEVELS[kind])].set_index("variant")[
            "macro_f1"
        ]
        drop = (worst - clean).sort_values()
        lines.append("Падение F1 при максимальном уровне:")
        lines.append("")
        for variant, value in drop.items():
            lines.append(f"* `{variant}`: {value:+.4f}")
        lines.append("")
    (out / "ROBUSTNESS.md").write_text("\n".join(lines), encoding="utf-8")

    # --- figures ----------------------------------------------------------
    colors = {
        "amp_raw": "#7f7f7f",
        "amp_butter": "#1f77b4",
        "amp_wavelet": "#2ca02c",
        "amp_phase": "#d62728",
        "phase_only": "#9467bd",
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, kind in zip(axes, APPLY_LEVELS):
        sub = df[df["corruption"] == kind]
        for variant, g in sub.groupby("variant"):
            g = g.sort_values("level")
            ax.plot(
                g["level"], g["macro_f1"], marker="o", label=variant,
                color=colors.get(variant), lw=1.6,
            )
        ax.set_title(kind)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 0.55)
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(fontsize=7)
    fig.suptitle("Robustness of 2D-CNN to channel impairments")
    fig.tight_layout()
    fig.savefig(out / "robustness_curves.png", dpi=170)
    plt.close(fig)

    print(f"[robustness] saved {out / 'robustness.csv'}")


if __name__ == "__main__":
    main()
