"""Training / evaluation engine."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .bench import benchmark_model
from .dataset import build_datasets
from .metrics import compute_metrics, primary_score
from .models.registry import build_model, count_parameters
from .paths import RESULTS_DIR
from .utils import (
    configure_threads,
    get_logger,
    human_time,
    resolve_device,
    save_json,
    set_seed,
)


def _make_loader(ds, batch_size: int, shuffle: bool, num_workers: int = 0):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=False,
    )


@torch.no_grad()
def evaluate(model, loader, device, task, class_names, criterion) -> tuple[dict, np.ndarray, np.ndarray]:
    """Run the model over a loader and return metrics + raw outputs."""
    model.eval()
    all_targets, all_outputs = [], []
    total_loss, n = 0.0, 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y if task == "single" else y.float())
        total_loss += float(loss) * x.shape[0]
        n += x.shape[0]

        if task == "single":
            all_outputs.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(y.cpu().numpy())
        else:
            all_outputs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_out = np.concatenate(all_outputs)
    metrics = compute_metrics(y_true, y_out, task=task, class_names=class_names)
    metrics["loss"] = total_loss / max(n, 1)
    return metrics, y_true, y_out


def run_training(
    *,
    cache_dir: str | Path,
    variant: str,
    model_name: str,
    out_root: str | Path | None = None,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    patience: int = 8,
    seed: int = 39,
    split_seed: int | None = None,
    width: float = 1.0,
    split: str = "within",
    test_env: str = "classroom",
    test_band: str = "5",
    augment: bool = True,
    per_sample_norm: bool = False,
    band: str | None = None,
    grad_clip: float = 1.0,
    threads: int = 0,
    num_workers: int = 0,
    bench: bool = True,
    device: str = "auto",
    run_name: str | None = None,
    verbose: bool = True,
) -> dict:
    """Train one (variant, architecture) pair and persist all artefacts."""
    out_root = Path(out_root) if out_root else RESULTS_DIR
    default_name = f"{variant}__{model_name}__{split}__s{seed}"
    if split_seed is not None and split_seed != seed:
        default_name += f"__sp{split_seed}"
    run_name = run_name or default_name
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger(f"train.{run_name}", run_dir / "train.log", console=verbose)
    set_seed(seed)
    threads = configure_threads(threads)
    resolved_device = resolve_device(device)
    device = resolved_device
    use_device = str(device) if device.type != "cpu" else "cpu"

    train_ds, val_ds, test_ds, info = build_datasets(
        cache_dir,
        variant,
        split=split,
        seed=seed,
        split_seed=split_seed,
        test_env=test_env,
        test_band=test_band,
        augment=augment,
        per_sample_norm=per_sample_norm,
        band=band,
    )
    meta = info["meta"]
    task = info["task"]
    class_names = meta["class_names"]
    seq_len, channels = info["seq_len"], info["channels"]

    train_loader = _make_loader(train_ds, batch_size, True, num_workers)
    val_loader = _make_loader(val_ds, max(128, batch_size), False, num_workers)
    test_loader = _make_loader(test_ds, max(128, batch_size), False, num_workers)

    log.info(
        f"run={run_name} | variant={variant} | model={model_name} | task={task} | "
        f"input={seq_len}x{channels} | split={split} | "
        f"train/val/test={len(train_ds)}/{len(val_ds)}/{len(test_ds)}"
    )
    log.info(info["variant_info"]["description"])

    model = build_model(
        model_name, in_channels=channels, num_classes=len(class_names), width=width
    ).to(device)
    n_params = count_parameters(model)
    log.info(f"parameters: {n_params:,} | threads: {threads} | device: {use_device}")

    if task == "single":
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        foreach=False if device.type == "privateuseone" else None,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01
    )

    history: list[dict] = []
    best_score = -np.inf
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y if task == "single" else y.float())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running_loss += loss.detach().item() * x.shape[0]
            seen += x.shape[0]
        scheduler.step()

        train_loss = running_loss / max(seen, 1)
        val_metrics, _, _ = evaluate(
            model, val_loader, device, task, class_names, criterion
        )
        score = primary_score(val_metrics, task)
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics.get("accuracy", val_metrics.get("subset_accuracy")),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_micro_f1": val_metrics.get("micro_f1"),
                "seconds": round(elapsed, 2),
            }
        )
        log.info(
            f"epoch {epoch:3d}/{epochs} | {elapsed:5.1f}s | "
            f"loss {train_loss:.4f} | val_loss {val_metrics['loss']:.4f} | "
            f"val_acc {history[-1]['val_accuracy']:.4f} | val_macroF1 {score:.4f}"
        )

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info(f"early stopping at epoch {epoch} (patience={patience})")
                break

    train_seconds = time.time() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics, y_true, y_out = evaluate(
        model, test_loader, device, task, class_names, criterion
    )

    bench_result = None
    if bench:
        # Benchmark the deployable CPU model, even if training used a GPU.
        if device.type != "cpu":
            model.cpu()
        bench_result = benchmark_model(
            model,
            (seq_len, channels),
            num_classes=len(class_names),
            task=task,
        )
        log.info(
            f"benchmark: {bench_result['parameters']:,} params, "
            f"{bench_result['gflops_per_sample']} GFLOPs/sample, "
            f"latency(b1) {bench_result['batch_1']['latency_mean_ms']:.2f} ms"
        )

    result = {
        "run": run_name,
        "model": model_name,
        "variant": variant,
        "task": task,
        "seed": seed,
        "width": width,
        "split": {
            "mode": split,
            "seed": seed if split_seed is None else split_seed,
            "test_env": test_env,
            "test_band": test_band,
            "sizes": {
                "train": len(train_ds),
                "val": len(val_ds),
                "test": len(test_ds),
            },
        },
        "data": {
            "cache": str(Path(cache_dir).resolve()),
            "channels": channels,
            "seq_len": seq_len,
            "fs": meta["fs"],
            "n_samples": meta["n_samples"],
            "band": band,
            "variant_description": info["variant_info"]["description"],
        },
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "patience": patience,
            "augment": augment,
            "per_sample_norm": per_sample_norm,
            "grad_clip": grad_clip,
            "threads": threads,
            "device": use_device,
        },
        "training": {
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_val_score": float(best_score),
            "seconds": round(train_seconds, 1),
        },
        "test": test_metrics,
        "bench": bench_result,
    }

    # --- persist artefacts -------------------------------------------------
    save_json(history, run_dir / "history.json")
    save_json(result, run_dir / "result.json")
    torch.save(
        {
            "state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "model": model_name,
            "variant": variant,
            "channels": channels,
            "seq_len": seq_len,
            "num_classes": len(class_names),
            "width": width,
            "class_names": class_names,
            "task": task,
        },
        run_dir / "model.pt",
    )
    np.savez(
        run_dir / "predictions.npz",
        y_true=y_true,
        y_pred=y_out,
        class_names=np.array(class_names),
    )
    np.savez(
        run_dir / "norm_stats.npz", mean=info["mean"], std=info["std"]
    )
    with open(run_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_metrics["classification_report"])
    save_json(
        {
            "splits": info["splits"],
            "meta_ids": meta["ids"],
            "class_names": class_names,
            "comparison": {
                "accuracy": test_metrics.get(
                    "accuracy", test_metrics.get("subset_accuracy")
                ),
                "macro_f1": test_metrics["macro_f1"],
                "params": n_params,
                "latency_ms": (bench_result or {})
                .get("batch_1", {})
                .get("latency_mean_ms"),
            },
        },
        run_dir / "split.json",
    )

    log.info(
        f"finished in {human_time(train_seconds)} | best epoch {best_epoch} | "
        f"test acc {test_metrics.get('accuracy', test_metrics.get('subset_accuracy')):.4f} | "
        f"test macroF1 {test_metrics['macro_f1']:.4f}"
    )
    return result
