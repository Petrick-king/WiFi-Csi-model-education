"""Classification metrics for single-label and multi-label tasks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    task: str = "single",
    class_names: list[str] | None = None,
    threshold: float = 0.5,
) -> dict:
    """Compute the metric block stored in ``result.json``.

    ``y_pred`` holds class indices for the single-label task and
    probabilities for the multi-label task.
    """
    y_true = np.asarray(y_true)
    if class_names is None:
        n_out = 1 if y_true.ndim == 1 else y_true.shape[-1]
        class_names = [str(i) for i in range(n_out)]

    if task == "single":
        y_true = np.asarray(y_true).astype(int).ravel()
        y_pred = np.asarray(y_pred).astype(int).ravel()
        labels = list(range(len(class_names)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            digits=4,
        )
        per_class_f1 = f1_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(
                f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            ),
            "weighted_f1": float(
                f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
            ),
            "per_class_f1": {
                name: float(v) for name, v in zip(class_names, per_class_f1)
            },
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

    y_true = (np.asarray(y_true) > 0.5).astype(int)
    y_prob = np.asarray(y_pred, dtype=np.float32)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_f1": float(
            f1_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "per_class_f1": {
            name: float(v)
            for name, v in zip(
                class_names,
                f1_score(y_true, y_pred, average=None, zero_division=0),
            )
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            zero_division=0,
            digits=4,
        ),
    }


def primary_score(metrics: dict, task: str) -> float:
    """The model-selection metric (maximised)."""
    return metrics["macro_f1"] if task == "single" else metrics["micro_f1"]
