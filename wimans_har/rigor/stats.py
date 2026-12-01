"""Bootstrap confidence intervals and paired comparisons."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of macro-F1 over the test samples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values[i] = macro_f1(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_difference(
    values_a: list[float], values_b: list[float]
) -> dict:
    """Paired difference ``a - b`` across seeds (descriptive statistics)."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    d = a - b
    return {
        "mean": float(d.mean()) if len(d) else float("nan"),
        "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "min": float(d.min()) if len(d) else float("nan"),
        "max": float(d.max()) if len(d) else float("nan"),
        "n": int(len(d)),
        "differences": d.tolist(),
    }
