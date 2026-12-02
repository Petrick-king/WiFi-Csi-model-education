"""Multi-user analysis: metrics per number of people in the room.

    python scripts/20_multiuser.py

Reads runs from ``results_multi`` (trained on ``cache/multi`` with
``--task multi``), computes subset accuracy / micro-F1 by user count and
writes ``MULTIUSER.md`` plus a figure.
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
from sklearn.metrics import accuracy_score, f1_score, hamming_loss  # noqa: E402

from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
    predict_logits,
)
from wimans_har.rigor.report import md_table, write_md  # noqa: E402
from wimans_har.utils import configure_threads  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(ROOT / "results_multi"))
    p.add_argument("--cache", default=str(ROOT / "cache" / "multi"))
    p.add_argument("--out", default=str(ROOT / "results_multi"))
    p.add_argument("--threads", type=int, default=6)
    return p.parse_args()


def main():
    args = parse_args()
    configure_threads(args.threads)
    results_dir = Path(args.results)
    out = Path(args.out)
    meta = load_meta_for_run(args.cache)
    users = np.asarray(meta["num_users"])
    rows = []
    per_class_rows = []

    for run_dir in sorted(results_dir.glob("*/result.json")):
        run_dir = run_dir.parent
        result, ckpt = load_run(run_dir)
        model = model_from_ckpt(ckpt)
        mean, std = load_norm(run_dir)
        splits = load_splits(run_dir)
        test_idx = np.asarray(splits["test"], dtype=np.int64)
        ds = make_dataset(
            args.cache, result["variant"], test_idx, meta, mean, std
        )
        logits, y_true = predict_logits(model, ds, batch_size=128)
        y_pred = (1.0 / (1.0 + np.exp(-logits)) >= 0.5).astype(int)
        y_true = (y_true > 0.5).astype(int)
        model_name = result["model"]

        for group in sorted(set(users[test_idx].tolist()), key=int):
            mask = users[test_idx] == group
            yt, yp = y_true[mask], y_pred[mask]
            rows.append(
                {
                    "model": model_name,
                    "num_users": int(group),
                    "windows": int(mask.sum()),
                    "subset_accuracy": float(accuracy_score(yt, yp)),
                    "micro_f1": float(
                        f1_score(yt, yp, average="micro", zero_division=0)
                    ),
                    "macro_f1": float(
                        f1_score(yt, yp, average="macro", zero_division=0)
                    ),
                    "hamming": float(hamming_loss(yt, yp)),
                }
            )
        for cls_i, cls_name in enumerate(meta["class_names"]):
            per_class_rows.append(
                {
                    "model": model_name,
                    "class": cls_name,
                    "f1": float(
                        f1_score(
                            y_true[:, cls_i], y_pred[:, cls_i],
                            average="binary", zero_division=0,
                        )
                    ),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out / "multiuser_by_users.csv", index=False)
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(out / "multiuser_per_class.csv", index=False)

    lines = ["# Multi-user режим (1–5 человек в комнате)", ""]
    lines.append(
        "Модели обучены на `cache/multi` (10 692 окна, 1–5 человек, "
        "multi-label на 9 активностей), BCE + сигмоида, порог 0.5. "
        "Метрики — по числу людей в окне."
    )
    lines.append("")
    lines.append("## По числу людей")
    lines.append("")
    lines.append(md_table(df.set_index("num_users")))
    lines.append("")
    lines.append("## F1 по классам")
    lines.append("")
    pivot = per_class.pivot_table(index="class", columns="model", values="f1")
    lines.append(md_table(pivot))
    lines.append("")
    lines.append(
        "**Как читать.** `subset_accuracy` — доля окон, где все 9 меток "
        "угаданы одновременно; с ростом числа людей она падает быстрее "
        "micro-F1, потому что нужно угадать несколько действий сразу."
    )
    write_md(out / "MULTIUSER.md", lines)

    # --- plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for model_name, g in df.groupby("model"):
        g = g.sort_values("num_users")
        ax.plot(g["num_users"], g["micro_f1"], "o-", label=f"{model_name} micro-F1")
        ax.plot(
            g["num_users"], g["subset_accuracy"], "s--",
            label=f"{model_name} subset acc",
        )
    ax.set_xlabel("people in the room")
    ax.set_ylabel("score")
    ax.set_xticks(sorted(df["num_users"].unique()))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Multi-user activity recognition vs number of people")
    fig.tight_layout()
    fig.savefig(out / "multiuser_curve.png", dpi=170)
    plt.close(fig)
    print(df.to_string(index=False))
    print(f"[multi] saved {out / 'MULTIUSER.md'}")


if __name__ == "__main__":
    main()
