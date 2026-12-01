"""Error analysis of the best model: per-class metrics, confusions,
environment/band breakdown, calibration and selective prediction.

    python scripts/15_error_analysis.py

Writes ``results/ERROR_ANALYSIS.md`` and figures under
``results/figures/error_analysis/``.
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
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from wimans_har.metrics import compute_metrics  # noqa: E402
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

DYNAMIC = ["walk", "jump", "rotation", "wave", "pick_up"]
STATIC = ["nothing", "sit_down", "stand_up", "lie_down"]


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> tuple[float, np.ndarray]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    value = 0.0
    rows = []
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if not mask.any():
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        value += mask.mean() * abs(acc - avg_conf)
        rows.append((bins[i], bins[i + 1], mask.sum(), avg_conf, acc))
    return float(value), np.asarray(rows)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = softmax(logits / t)
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    result = minimize_scalar(nll, bounds=(0.5, 8.0), method="bounded")
    return float(result.x)


def coverage_curve(probs: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    order = np.argsort(-conf)
    rows = []
    for frac in np.linspace(0.1, 1.0, 10):
        k = max(1, int(round(frac * len(y))))
        idx = order[:k]
        rows.append(
            {
                "coverage": frac,
                "coverage_pct": f"{frac*100:4.0f} %",
                "accuracy": float((pred[idx] == y[idx]).mean()),
                "threshold": float(conf[idx].min()),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    parser.add_argument("--run", default=None)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--out", default=str(ROOT / "results" / "figures" / "error_analysis")
    )
    args = parser.parse_args()
    configure_threads(args.threads)

    results_dir = Path(args.results)
    if args.run:
        run_dir = results_dir / args.run
    else:
        best, best_f1 = None, -1.0
        for p in results_dir.glob("*/result.json"):
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["split"]["mode"] != "within_clip":
                continue
            f1 = r["test"]["macro_f1"]
            if f1 > best_f1:
                best, best_f1 = p.parent, f1
        if best is None:
            raise SystemExit("no within_clip runs found")
        run_dir = best

    result, ckpt = load_run(run_dir)
    model = model_from_ckpt(ckpt)
    mean, std = load_norm(run_dir)
    meta = load_meta_for_run(args.cache)
    class_names = meta["class_names"]
    labels = np.asarray(meta["labels"])
    splits = load_splits(run_dir)

    val_ds = make_dataset(
        args.cache, result["variant"], splits["val"], meta, mean, std
    )
    test_ds = make_dataset(
        args.cache, result["variant"], splits["test"], meta, mean, std
    )
    val_logits, val_y = predict_logits(model, val_ds)
    test_logits, test_y = predict_logits(model, test_ds)
    test_pred = test_logits.argmax(axis=1)
    metrics = compute_metrics(
        test_y, test_pred, task="single", class_names=class_names
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test_idx = np.asarray(splits["test"], dtype=np.int64)

    # --- per class --------------------------------------------------------
    cm = confusion_matrix(test_y, test_pred, labels=list(range(len(class_names))))
    support = cm.sum(axis=1)
    per_class = pd.DataFrame(
        {
            "класс": class_names,
            "F1": [metrics["per_class_f1"][c] for c in class_names],
            "support": support.astype(int),
            "доля верных": [
                float(cm[i, i] / support[i]) if support[i] else 0.0
                for i in range(len(class_names))
            ],
        }
    )

    # --- top confusions ---------------------------------------------------
    conf_rows = []
    for i, name in enumerate(class_names):
        for j, pred_name in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                conf_rows.append(
                    {"истина": name, "предсказано": pred_name, "окон": int(cm[i, j])}
                )
    top_conf = (
        pd.DataFrame(conf_rows)
        .sort_values("окон", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )

    # --- dynamic vs static ------------------------------------------------
    def group_f1(group: list[str]) -> float:
        idx = [i for i, c in enumerate(class_names) if c in group]
        mask = np.isin(test_y, idx)
        return float(
            f1_score(test_y[mask], test_pred[mask], labels=idx,
                     average="macro", zero_division=0)
        )

    dyn_f1, stat_f1 = group_f1(DYNAMIC), group_f1(STATIC)

    # --- environment / band ----------------------------------------------
    env = np.asarray(meta["environment"])[test_idx]
    band = np.asarray(meta["band"])[test_idx]
    group_rows = []
    for key, values in [("environment", env), ("band", band)]:
        for value in sorted(set(values.tolist())):
            mask = values == value
            group_rows.append(
                {
                    "разрез": key,
                    "значение": value,
                    "окон": int(mask.sum()),
                    "accuracy": float((test_pred[mask] == test_y[mask]).mean()),
                    "macro-F1": float(
                        f1_score(
                            test_y[mask], test_pred[mask],
                            labels=list(range(len(class_names))),
                            average="macro", zero_division=0,
                        )
                    ),
                }
            )
    group_df = pd.DataFrame(group_rows)

    # --- calibration / reject --------------------------------------------
    probs = softmax(test_logits)
    ece_before, bins = ece(probs, test_y)
    temperature = fit_temperature(val_logits, val_y)
    ece_after, bins_after = ece(softmax(test_logits / temperature), test_y)
    cov = coverage_curve(probs, test_y)

    # --- report -----------------------------------------------------------
    lines = ["# Анализ ошибок лучшей модели", ""]
    lines.append(f"Запуск: **`{result['run']}`**")
    lines.append("")
    lines.append(
        f"Test: **{len(test_y)}** окон, accuracy = **{metrics['accuracy']:.4f}**, "
        f"macro-F1 = **{metrics['macro_f1']:.4f}**."
    )
    lines.append("")
    lines.append("## По классам")
    lines.append("")
    lines.append(md_table(per_class.set_index("класс")))
    lines.append("")
    lines.append("## Самые частые путаницы")
    lines.append("")
    lines.append(md_table(top_conf.set_index("истина")))
    lines.append("")
    lines.append("## Динамические vs статические действия")
    lines.append("")
    lines.append(
        f"* динамические ({', '.join(DYNAMIC)}): macro-F1 = **{dyn_f1:.4f}**"
    )
    lines.append(
        f"* статические ({', '.join(STATIC)}): macro-F1 = **{stat_f1:.4f}**"
    )
    lines.append("")
    lines.append("## Разрез по комнате и диапазону")
    lines.append("")
    lines.append(md_table(group_df.set_index("разрез")))
    lines.append("")
    lines.append("## Калибровка и отказ от ответа")
    lines.append("")
    lines.append(f"* ECE до калибровки: **{ece_before:.4f}**")
    lines.append(f"* Температура, подобранная на validation: **{temperature:.3f}**")
    lines.append(f"* ECE после калибровки: **{ece_after:.4f}**")
    lines.append("")
    lines.append(md_table(cov.set_index("coverage_pct")[["accuracy", "threshold"]]))
    lines.append("")
    lines.append(
        "Порог уверенности позволяет торговать покрытием: при покрытии 80 % "
        "точность выше, а 20 % самых неуверенных окон можно отправлять "
        "человеку/в дообучение. Это практический режим для продукта."
    )
    lines.append("")
    write_md(results_dir / "ERROR_ANALYSIS.md", lines)

    # --- figures ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.bar(per_class["класс"], per_class["F1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1 (test)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1.png", dpi=170)
    plt.close(fig)

    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j]:
                ax.text(
                    j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                    color="w" if cm_norm[i, j] > 0.5 else "k",
                )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "confusion_normalized.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.plot(bins[:, 3], bins[:, 4], "o-", label="before")
    valid = bins_after
    ax.plot(valid[:, 3], valid[:, 4], "s-", label="after temperature")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Reliability diagram")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(cov["coverage"] * 100, cov["accuracy"], "o-")
    ax.set_xlabel("coverage, %")
    ax.set_ylabel("accuracy on retained windows")
    ax.set_title("Selective prediction: accuracy vs coverage")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "coverage_accuracy.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.bar(
        group_df["разрез"] + ": " + group_df["значение"],
        group_df["accuracy"],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy by environment and band (test)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "group_accuracy.png", dpi=170)
    plt.close(fig)

    print(f"[error] {result['run']} -> {results_dir / 'ERROR_ANALYSIS.md'}")


if __name__ == "__main__":
    main()
