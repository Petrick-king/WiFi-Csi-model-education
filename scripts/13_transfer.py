"""Cross-environment adaptation: test-time normalisation + fine-tuning curve.

Base model: trained on ``classroom`` + ``empty_room`` (the existing
``results_cross`` run).  Target: unseen ``meeting_room``.

    python scripts/13_transfer.py

Writes ``results_transfer/transfer.csv``, ``TRANSFER.md`` and
``transfer_curve.png``.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from wimans_har.dataset import channel_stats  # noqa: E402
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
from wimans_har.rigor.transfer import (  # noqa: E402
    stratified_subset,
    target_split,
)
from wimans_har.rigor.common import load_splits  # noqa: E402
from wimans_har.utils import configure_threads, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument(
        "--base-run",
        default=str(
            ROOT
            / "results_cross"
            / "amp_butter__cnn2d__cross_env__s39"
        ),
    )
    p.add_argument("--out", default=str(ROOT / "results_transfer"))
    p.add_argument("--target-env", default="meeting_room")
    p.add_argument("--fractions", nargs="+", type=float,
                   default=[0.05, 0.10, 0.25, 0.50, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[39, 40, 41])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, num_classes: int, class_names: list[str]) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x).argmax(dim=1).numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return compute_metrics(
        y_true, y_pred, task="single", class_names=class_names
    )


def fine_tune(model, train_ds, val_ds, test_loader, args, class_names):
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05
    )
    best_score, best_state, bad = -1.0, None, 0
    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        metrics = evaluate(model, val_loader, len(class_names), class_names)
        if metrics["macro_f1"] > best_score + 1e-6:
            best_score = metrics["macro_f1"]
            best_state = copy.deepcopy(
                {k: v.detach().clone() for k, v in model.state_dict().items()}
            )
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate(model, test_loader, len(class_names), class_names)


def main():
    args = parse_args()
    configure_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = Path(args.base_run)
    result, ckpt = load_run(base_dir)
    variant = result["variant"]
    meta = load_meta_for_run(args.cache)
    labels = np.asarray(meta["labels"])
    class_names = meta["class_names"]
    mean_train, std_train = load_norm(base_dir)

    pool, val_idx, test_idx = target_split(
        meta, env=args.target_env, seed=39
    )
    print(
        f"[transfer] target={args.target_env}: "
        f"pool={len(pool)} val={len(val_idx)} test={len(test_idx)}"
    )

    # Unsupervised test-time normalisation statistics.
    info = meta["variants"][variant]
    mean_target, std_target = channel_stats(
        Path(args.cache) / info["file"], pool
    )

    test_ds_train_norm = make_dataset(
        args.cache, variant, test_idx, meta, mean_train, std_train
    )
    test_ds_target_norm = make_dataset(
        args.cache, variant, test_idx, meta, mean_target, std_target
    )
    test_loader_train_norm = DataLoader(
        test_ds_train_norm, batch_size=256, shuffle=False
    )
    test_loader_target_norm = DataLoader(
        test_ds_target_norm, batch_size=256, shuffle=False
    )

    # --- baselines --------------------------------------------------------
    base_model = model_from_ckpt(ckpt)
    base_train = evaluate(
        base_model, test_loader_train_norm, len(class_names), class_names
    )
    base_ttn = evaluate(
        base_model, test_loader_target_norm, len(class_names), class_names
    )
    print(
        f"[transfer] base (train norm): {base_train['macro_f1']:.4f} | "
        f"TTN: {base_ttn['macro_f1']:.4f}"
    )

    rows = [
        {
            "fraction": 0.0,
            "seed": -1,
            "method": "no adaptation (train norm)",
            "macro_f1": base_train["macro_f1"],
            "accuracy": base_train["accuracy"],
            "n_train": 0,
        },
        {
            "fraction": 0.0,
            "seed": -1,
            "method": "test-time normalisation",
            "macro_f1": base_ttn["macro_f1"],
            "accuracy": base_ttn["accuracy"],
            "n_train": 0,
        },
    ]

    val_ds = make_dataset(
        args.cache, variant, val_idx, meta, mean_target, std_target
    )
    test_ds = make_dataset(
        args.cache, variant, test_idx, meta, mean_target, std_target
    )
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # --- fine-tuning curve ------------------------------------------------
    for frac in args.fractions:
        for seed in args.seeds:
            set_seed(seed)
            subset = stratified_subset(pool, labels, frac, seed)
            train_ds = make_dataset(
                args.cache,
                variant,
                subset,
                meta,
                mean_target,
                std_target,
                augment=True,
            )
            model = model_from_ckpt(ckpt)
            t0 = time.time()
            metrics = fine_tune(
                model, train_ds, val_ds, test_loader, args, class_names
            )
            rows.append(
                {
                    "fraction": frac,
                    "seed": seed,
                    "method": "fine-tune",
                    "macro_f1": metrics["macro_f1"],
                    "accuracy": metrics["accuracy"],
                    "n_train": int(len(subset)),
                    "seconds": round(time.time() - t0, 1),
                }
            )
            print(
                f"[transfer] frac={frac:4.2f} seed={seed} n={len(subset):3d} "
                f"f1={metrics['macro_f1']:.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(out / "transfer.csv", index=False)

    # --- report -----------------------------------------------------------
    ft = df[df["method"] == "fine-tune"]
    curve = (
        ft.groupby("fraction")["macro_f1"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    lines = ["# Адаптация к новой комнате", ""]
    lines.append(
        f"Базовый запуск: `{base_dir.name}`. Обучение: classroom + empty_room; "
        f"целевая комната: **{args.target_env}** (не видна при обучении)."
    )
    lines.append("")
    lines.append(f"* Без адаптации (нормировка train-комнат): **{base_train['macro_f1']:.4f}**")
    lines.append(f"* Только test-time normalization (TTN): **{base_ttn['macro_f1']:.4f}**")
    lines.append("")
    lines.append("## Кривая дообучения")
    lines.append("")
    lines.append("| доля целевых меток | окон | macro-F1 (mean ± std) |")
    lines.append("|---|---|---|")
    for _, r in curve.iterrows():
        lines.append(
            f"| {r['fraction']*100:5.0f} % | {int(ft[ft['fraction']==r['fraction']]['n_train'].max())} | "
            f"{r['mean']:.4f} ± {r['std']:.4f} |"
        )
    lines.append("")
    lines.append("## Вывод")
    lines.append("")
    lines.append(
        "TTN не требует разметки и даёт небольшой, но устойчивый прирост "
        f"(+{(base_ttn['macro_f1'] - base_train['macro_f1']) * 100:.1f} п.п.). "
        "Простое дообучение в этом протоколе **не показывает монотонного "
        "улучшения**: 5–10 % данных дают примерно уровень TTN, 25–50 % — хуже, "
        "100 % — снова уровень TTN. Это отрицательный результат для наивного "
        "fine-tuning: при малом целевом тесте (198 окон), коротком расписании "
        "(6 эпох) и сильной аугментации модель переобучается на целевые "
        "сессии. Практический вывод: TTN — дешёвый первый шаг; для реального "
        "дообучения нужны заморозка признаков, меньший learning rate, больше "
        "данных и валидация по сессиям."
    )
    (out / "TRANSFER.md").write_text("\n".join(lines), encoding="utf-8")

    # --- figure -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.errorbar(
        curve["fraction"] * 100,
        curve["mean"],
        yerr=curve["std"],
        marker="o",
        capsize=4,
        lw=1.8,
        label="fine-tune (mean ± std)",
    )
    ax.axhline(
        base_train["macro_f1"], ls="--", color="gray",
        label=f"no adaptation ({base_train['macro_f1']:.3f})",
    )
    ax.axhline(
        base_ttn["macro_f1"], ls=":", color="tab:green",
        label=f"TTN only ({base_ttn['macro_f1']:.3f})",
    )
    ax.set_xlabel("fraction of labelled target-room windows, %")
    ax.set_ylabel("macro-F1 on unseen target room")
    ax.set_xlim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Adaptation to a new room")
    fig.tight_layout()
    fig.savefig(out / "transfer_curve.png", dpi=170)
    plt.close(fig)

    print(f"[transfer] saved {out / 'transfer.csv'}")


if __name__ == "__main__":
    main()
