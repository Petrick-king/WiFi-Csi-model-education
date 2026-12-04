"""Open-set experiment: hold out one activity class and detect it as unknown.

    python scripts/21_openset.py --unknown jump wave

For each held-out class we train an 8-class 2D-CNN and score known vs unknown
windows with max-softmax, energy and Mahalanobis distance in logit space.
Reports AUROC and TPR at 5 % FPR.
"""

from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import f1_score, roc_auc_score, roc_curve  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from wimans_har.annotations import load_meta  # noqa: E402
from wimans_har.dataset import CSIDataset, channel_stats, split_indices  # noqa: E402
from wimans_har.models.registry import build_model  # noqa: E402
from wimans_har.rigor.report import md_table, write_md  # noqa: E402
from wimans_har.utils import configure_threads, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--variant", default="amp_butter")
    p.add_argument("--unknown", nargs="+", default=["jump", "wave"])
    p.add_argument("--out", default=str(ROOT / "results_openset"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--split", default="within_clip")
    p.add_argument("--split-seed", type=int, default=None)
    return p.parse_args()


def evaluate(model, loader, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x).numpy())
            ys.append(y.numpy())
    return np.concatenate(logits), np.concatenate(ys)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def energy(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    return np.log(np.exp(z).sum(axis=1)) + logits.max(axis=1)


def fit_mahalanobis(
    logits: np.ndarray, y: np.ndarray, n_classes: int, reg: float = 1e-3
):
    """Class means and shared covariance in logit space."""
    means = np.stack(
        [logits[y == c].mean(axis=0) for c in range(n_classes)]
    )
    cov = np.cov(logits.T) + reg * np.eye(logits.shape[1])
    return means, np.linalg.pinv(cov)


def mahalanobis_score(
    logits: np.ndarray, means: np.ndarray, inv_cov: np.ndarray
) -> np.ndarray:
    """Minimum Mahalanobis distance to a known class mean (higher = OOD)."""
    distances = []
    for mu in means:
        diff = logits - mu
        distances.append(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))
    return np.min(np.stack(distances), axis=0)


def train_known(
    train_ds, val_ds, channels: int, n_classes: int, args
) -> nn.Module:
    set_seed(args.seed)
    model = build_model("cnn2d", in_channels=channels, num_classes=n_classes)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        probs, y = evaluate(model, val_loader, n_classes)
        probs = softmax_np(probs)
        f1 = f1_score(y, probs.argmax(1), average="macro", zero_division=0)
        print(f"    epoch {epoch:2d}/{args.epochs}: val macro-F1 {f1:.4f}")
        if f1 > best + 1e-6:
            best, bad = f1, 0
            best_state = copy.deepcopy(
                {k: v.detach().clone() for k, v in model.state_dict().items()}
            )
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main():
    args = parse_args()
    configure_threads(args.threads)
    cache = Path(args.cache)
    meta = load_meta(cache / "meta.json")
    info = meta["variants"][args.variant]
    path = cache / info["file"]
    labels = np.asarray(meta["labels"])
    class_names = meta["class_names"]
    splits = split_indices(
        meta,
        mode=args.split,
        seed=args.seed if args.split_seed is None else args.split_seed,
    )
    mean, std = channel_stats(path, splits["train"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for unknown in args.unknown:
        if unknown not in class_names:
            raise SystemExit(f"unknown class {unknown!r}")
        known_names = [c for c in class_names if c != unknown]
        old_to_new = {
            class_names.index(c): i for i, c in enumerate(known_names)
        }
        y_new = np.full(len(labels), -1, dtype=np.int64)
        for old, new in old_to_new.items():
            y_new[labels == old] = new
        unknown_idx = np.flatnonzero(labels == class_names.index(unknown))

        def subset(indices):
            return indices[y_new[indices] >= 0]

        train_ds = CSIDataset(
            path, subset(splits["train"]), y_new, mean, std,
            task="single", augment=True, seed=args.seed,
        )
        val_ds = CSIDataset(
            path, subset(splits["val"]), y_new, mean, std,
            task="single", augment=False, seed=args.seed + 1,
        )
        test_known_ds = CSIDataset(
            path, subset(splits["test"]), y_new, mean, std,
            task="single", augment=False, seed=args.seed + 2,
        )
        unknown_ds = CSIDataset(
            path, unknown_idx, np.zeros(len(labels), dtype=np.int64), mean, std,
            task="single", augment=False, seed=0,
        )
        print(
            f"[openset] unknown={unknown}: train={len(train_ds)} val={len(val_ds)} "
            f"test_known={len(test_known_ds)} unknown={len(unknown_ds)}"
        )
        model = train_known(
            train_ds, val_ds, info["channels"], len(known_names), args
        )
        known_loader = DataLoader(test_known_ds, batch_size=256, shuffle=False)
        unknown_loader = DataLoader(unknown_ds, batch_size=256, shuffle=False)
        known_logits, known_y = evaluate(model, known_loader, len(known_names))
        unknown_logits, _ = evaluate(model, unknown_loader, len(known_names))
        known_prob = softmax_np(known_logits)
        unknown_prob = softmax_np(unknown_logits)

        train_fit_ds = CSIDataset(
            path, subset(splits["train"]), y_new, mean, std,
            task="single", augment=False, seed=args.seed,
        )
        fit_loader = DataLoader(train_fit_ds, batch_size=256, shuffle=False)
        fit_logits, fit_y = evaluate(model, fit_loader, len(known_names))
        mah_means, mah_inv = fit_mahalanobis(
            fit_logits, fit_y, len(known_names)
        )

        score_pairs = {
            "max_softmax": (-known_prob.max(axis=1), -unknown_prob.max(axis=1)),
            "energy": (-energy(known_logits), -energy(unknown_logits)),
            "mahalanobis": (
                mahalanobis_score(known_logits, mah_means, mah_inv),
                mahalanobis_score(unknown_logits, mah_means, mah_inv),
            ),
        }
        for score_name, (ks, us) in score_pairs.items():
            y_score = np.concatenate([ks, us])
            y_bin = np.concatenate([np.zeros(len(ks)), np.ones(len(us))])
            auroc = roc_auc_score(y_bin, y_score)
            fpr, tpr, thr = roc_curve(y_bin, y_score)
            # TPR at FPR <= 5 %
            idx = np.searchsorted(fpr, 0.05, side="right") - 1
            idx = max(idx, 0)
            tpr5 = float(tpr[idx])
            acc_known = float(
                (known_prob.argmax(1) == known_y).mean()
            )
            macro_f1 = float(
                f1_score(known_y, known_prob.argmax(1), average="macro", zero_division=0)
            )
            rows.append(
                {
                    "unknown": unknown,
                    "score": score_name,
                    "auroc": float(auroc),
                    "tpr_at_fpr5": tpr5,
                    "known_accuracy": acc_known,
                    "known_macro_f1": macro_f1,
                    "n_known": len(ks),
                    "n_unknown": len(us),
                }
            )
            if score_name == "max_softmax":
                fig, ax = plt.subplots(figsize=(5.2, 4.2))
                ax.plot(fpr, tpr, lw=2, label=f"AUROC={auroc:.3f}")
                ax.axvline(0.05, ls="--", color="gray", label="FPR=5 %")
                ax.set_xlabel("FPR")
                ax.set_ylabel("TPR (unknown detected)")
                ax.set_title(f"Open-set: unknown = {unknown}")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f"roc_{unknown}.png", dpi=170)
                plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out / "openset.csv", index=False)
    lines = ["# Open-set: обнаружение неизвестного действия", ""]
    lines.append(
        "Один класс полностью исключается из обучения; модель должна "
        "отличить его окна от известных. Оценки: max-softmax, energy и "
        "Mahalanobis-расстояние в пространстве логитов."
    )
    lines.append("")
    lines.append(md_table(df.set_index("unknown"), 4))
    lines.append("")
    lines.append(
        "**Как читать.** AUROC 0.5 — случайно, 1.0 — идеально. "
        "`tpr_at_fpr5` — доля неизвестных, которую поймаем, если разрешим "
        "ложно отвергать не более 5 % известных. Это практический режим для "
        "продукта: неизвестное действие не должно молча превращаться в "
        "один из девяти классов."
    )
    write_md(out / "OPENSET.md", lines)
    print(df.to_string(index=False))
    print(f"[openset] saved {out / 'OPENSET.md'}")


if __name__ == "__main__":
    main()
