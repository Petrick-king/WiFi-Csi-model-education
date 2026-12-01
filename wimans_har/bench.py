"""Inference-cost benchmark: latency, throughput, parameters and FLOPs."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .models.registry import count_parameters


def _measure_latency(
    model: nn.Module,
    x: torch.Tensor,
    *,
    warmup: int = 5,
    iters: int = 30,
) -> dict:
    """Wall-clock latency of a forward pass (CPU, single thread pool fixed)."""
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000.0)  # ms

    times = np.asarray(times)
    return {
        "latency_mean_ms": float(times.mean()),
        "latency_median_ms": float(np.median(times)),
        "latency_p95_ms": float(np.percentile(times, 95)),
        "latency_std_ms": float(times.std()),
    }


def _count_flops(model: nn.Module, x: torch.Tensor) -> float | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad():
            with FlopCounterMode(display=False) as counter:
                model(x)
        return float(counter.get_total_flops())
    except Exception:
        return None


def benchmark_model(
    model: nn.Module,
    input_shape: tuple[int, int],
    *,
    num_classes: int,
    task: str = "single",
    batch_sizes: tuple[int, ...] = (1, 32),
    warmup: int = 5,
    iters: int = 30,
) -> dict:
    """Return a dictionary with the efficiency profile of the model.

    ``input_shape`` is ``(seq_len, channels)``; the per-sample latency at
    batch 1 is the number that matters for real-time deployment.
    """
    model.eval()
    result: dict = {
        "parameters": count_parameters(model),
        "model_size_mb": round(
            count_parameters(model) * 4 / 2**20, 3
        ),  # float32 weights
    }

    for bs in batch_sizes:
        x = torch.zeros((bs,) + tuple(input_shape), dtype=torch.float32)
        stats = _measure_latency(model, x, warmup=warmup, iters=iters)
        result[f"batch_{bs}"] = stats
        result[f"throughput_{bs}_samples_per_s"] = float(
            bs / (stats["latency_mean_ms"] / 1000.0)
        )

    x1 = torch.zeros((1,) + tuple(input_shape), dtype=torch.float32)
    flops = _count_flops(model, x1)
    result["flops_per_sample"] = flops
    result["gflops_per_sample"] = None if flops is None else round(flops / 1e9, 4)
    result["input_shape"] = list(input_shape)
    result["task"] = task
    result["num_classes"] = num_classes
    return result
