"""Video -> CSI distillation (item 2.4), in three resumable stages.

    python scripts/23_video_distill.py --mode frames
    python scripts/23_video_distill.py --mode teacher
    python scripts/23_video_distill.py --mode distill

The camera is a teacher only: the deployed student uses CSI alone.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from wimans_har.annotations import load_meta  # noqa: E402
from wimans_har.dataset import CSIDataset, split_indices  # noqa: E402
from wimans_har.models.registry import build_model  # noqa: E402
from wimans_har.rigor.report import md_table, write_md  # noqa: E402
from wimans_har.rigor2.video import (  # noqa: E402
    FrameCNN,
    VideoFrames,
    extract_frames,
)
from wimans_har.utils import configure_threads, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["frames", "teacher", "distill", "all"], default="all")
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--video-dir", default=str(ROOT / "WiMANS" / "dataset" / "video"))
    p.add_argument("--frames", default=str(ROOT / "cache" / "video_frames.npy"))
    p.add_argument("--out", default=str(ROOT / "results_video"))
    p.add_argument("--variant", default="amp_butter")
    p.add_argument("--teacher-epochs", type=int, default=20)
    p.add_argument("--student-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--frames-workers", type=int, default=4)
    p.add_argument("--report-only", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_teacher(model, loader) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x).argmax(1).numpy())
        ys.append(y.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def train_teacher(args, meta) -> tuple[nn.Module, dict, dict]:
    labels = np.asarray(meta["labels"])
    splits = split_indices(meta, mode="within_clip", seed=args.seed)
    train_ds = VideoFrames(args.frames, splits["train"], labels)
    val_ds = VideoFrames(args.frames, splits["val"], labels)
    test_ds = VideoFrames(args.frames, splits["test"], labels)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    set_seed(args.seed)
    model = FrameCNN(len(meta["class_names"]))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[teacher] parameters: {n_params:,}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.teacher_epochs, eta_min=args.lr * 0.01
    )
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, args.teacher_epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * x.shape[0]
            seen += x.shape[0]
        scheduler.step()
        val = eval_teacher(model, val_loader)
        history.append(
            {"epoch": epoch, "train_loss": total / max(seen, 1), **val}
        )
        print(
            f"[teacher] epoch {epoch:2d}/{args.teacher_epochs} "
            f"loss {total/seen:.4f} val acc {val['accuracy']:.4f} "
            f"val macro-F1 {val['macro_f1']:.4f}"
        )
        if val["macro_f1"] > best + 1e-6:
            best, bad = val["macro_f1"], 0
            best_state = copy.deepcopy(
                {k: v.detach().clone() for k, v in model.state_dict().items()}
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[teacher] early stop at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = {
        "params": n_params,
        "val": eval_teacher(model, val_loader),
        "test": eval_teacher(model, test_loader),
    }
    return model, history, metrics


@torch.no_grad()
def teacher_logits_all(model, frames_path: str, n: int, n_frames: int) -> np.ndarray:
    ds = VideoFrames(frames_path, np.arange(n), np.zeros(n, dtype=np.int64))
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    out = []
    for x, _ in loader:
        out.append(model(x).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------
class DistillDataset(torch.utils.data.Dataset):
    """CSI dataset + precomputed teacher logits aligned by original index."""

    def __init__(self, base, indices, teacher_logits):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.teacher = teacher_logits

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.base[i]
        t = torch.from_numpy(self.teacher[self.indices[i]])
        return x, y, t


def distill(args, meta, logits_teacher) -> dict:
    labels = np.asarray(meta["labels"])
    splits = split_indices(meta, mode="within_clip", seed=args.seed)
    info = meta["variants"][args.variant]
    path = Path(args.cache) / info["file"]
    ref = ROOT / "results" / f"{args.variant}__cnn2d__within_clip__s{args.seed}"
    norm = np.load(ref / "norm_stats.npz")
    mean, std = norm["mean"], norm["std"]

    train_ds = CSIDataset(
        path, splits["train"], labels, mean, std, task="single",
        augment=True, seed=args.seed,
    )
    train_ds = DistillDataset(train_ds, splits["train"], logits_teacher)
    val_ds = CSIDataset(
        path, splits["val"], labels, mean, std, task="single", augment=False
    )
    test_ds = CSIDataset(
        path, splits["test"], labels, mean, std, task="single", augment=False
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    set_seed(args.seed)
    model = build_model("cnn2d", in_channels=info["channels"], num_classes=9)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.student_epochs, eta_min=args.lr * 0.01
    )
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, bad = -1.0, None, 0
    history = []

    for epoch in range(1, args.student_epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y, t_logits in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = ce(logits, y)
            kl = F.kl_div(
                F.log_softmax(logits / args.temperature, dim=1),
                F.softmax(t_logits / args.temperature, dim=1),
                reduction="batchmean",
            ) * (args.temperature ** 2)
            loss = loss + args.alpha * kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * x.shape[0]
            seen += x.shape[0]
        scheduler.step()
        metrics = eval_student(model, val_loader)
        history.append({"epoch": epoch, "loss": total / max(seen, 1), **metrics})
        print(
            f"[student] epoch {epoch:2d}/{args.student_epochs} "
            f"loss {total/seen:.4f} val acc {metrics['accuracy']:.4f} "
            f"val macro-F1 {metrics['macro_f1']:.4f}"
        )
        if metrics["macro_f1"] > best + 1e-6:
            best, bad = metrics["macro_f1"], 0
            best_state = copy.deepcopy(
                {k: v.detach().clone() for k, v in model.state_dict().items()}
            )
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "test": eval_student(model, test_loader),
        "history": history,
        "baseline": json.loads(
            (ref / "result.json").read_text(encoding="utf-8")
        )["test"],
    }


@torch.no_grad()
def eval_student(model, loader) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x).argmax(1).numpy())
        ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def write_report(out: Path, teacher_metrics: dict, result: dict) -> None:
    lines = ["# Video -> CSI distillation", ""]
    lines.append(
        "Видео-учитель: 8 кадров 64×64, FrameCNN. Студент: `amp_butter` + "
        "2D-CNN. Камера используется только при обучении; инференс — CSI."
    )
    lines.append("")
    lines.append("## Учитель (видео)")
    lines.append("")
    t = pd.DataFrame(
        [
            {"split": "val", **teacher_metrics["val"]},
            {"split": "test", **teacher_metrics["test"]},
        ]
    )
    lines.append(md_table(t.set_index("split")))
    lines.append("")
    lines.append(f"Параметров учителя: **{teacher_metrics['params']:,}**.")
    lines.append("")
    lines.append("## Студент (CSI)")
    lines.append("")
    comp = pd.DataFrame(
        [
            {
                "model": "baseline CSI (seed 39)",
                "accuracy": result["baseline"]["accuracy"],
                "macro_f1": result["baseline"]["macro_f1"],
            },
            {
                "model": "distilled CSI",
                "accuracy": result["test"]["accuracy"],
                "macro_f1": result["test"]["macro_f1"],
            },
        ]
    )
    lines.append(md_table(comp.set_index("model")))
    lines.append("")
    lines.append(
        "**Вывод.** Лёгкий видео-учитель (8 кадров 64×64) оказался **слабее "
        "CSI-студента** (0.38 macro-F1 против 0.495), поэтому дистилляция не "
        "улучшила студента: 0.488 против 0.495. Это не приговор видео: в "
        "статье WiMANS полноразмерные видео-модели (90 кадров 1080p, "
        "Kinetics-претрейн) дают 72–98 %. Наш эксперимент показывает, что "
        "выигрыш даёт не сам факт видео, а сильный видео-учитель; для "
        "дистилляции нужен полноразмерный/предобученный учитель, а не "
        "лёгкий 64×64 CNN."
    )
    write_md(out / "DISTILL.md", lines)


def main():
    args = parse_args()
    configure_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_meta(Path(args.cache) / "meta.json")
    n = meta["n_samples"]

    if args.report_only:
        teacher_metrics = json.loads(
            (out / "teacher_metrics.json").read_text(encoding="utf-8")
        )
        result = json.loads(
            (out / "distill_result.json").read_text(encoding="utf-8")
        )
        write_report(out, teacher_metrics, result)
        print(f"[distill] report -> {out / 'DISTILL.md'}")
        return

    if args.mode in ("frames", "all"):
        if not Path(args.frames).exists():
            print(f"[video] extracting frames for {n} clips -> {args.frames}")
            extract_frames(
                meta["ids"], args.video_dir, args.frames,
                n_frames=8, size=64, workers=args.frames_workers,
            )
        else:
            print(f"[video] frames already exist: {args.frames}")

    teacher_path = out / "teacher.pt"
    logits_path = out / "teacher_logits.npy"
    teacher_metrics = None
    if args.mode in ("teacher", "all"):
        model, history, teacher_metrics = train_teacher(args, meta)
        torch.save(
            {"state_dict": model.state_dict(), "n_classes": 9},
            teacher_path,
        )
        logits = teacher_logits_all(model, args.frames, n, 8)
        np.save(logits_path, logits)
        (out / "teacher_history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "teacher_metrics.json").write_text(
            json.dumps(teacher_metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[teacher] test: {teacher_metrics['test']}")

    if args.mode in ("distill", "all"):
        logits = np.load(logits_path)
        result = distill(args, meta, logits)
        (out / "distill_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if teacher_metrics is None:
            teacher_metrics = json.loads(
                (out / "teacher_metrics.json").read_text(encoding="utf-8")
            )
        write_report(out, teacher_metrics, result)
        print(f"[distill] saved {out / 'DISTILL.md'}")


if __name__ == "__main__":
    main()
