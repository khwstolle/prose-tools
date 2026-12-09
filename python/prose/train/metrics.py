"""Evaluation metrics for token-classification line-break training."""

from __future__ import annotations

from typing import Any

import numpy as np


def binary_metrics(
    fp: int,
    tp: int,
    fn: int,
    tn: int | None = None,
    prefix: str | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics from confusion counts, with an optional key prefix."""

    def safe_div(a: float, b: float) -> float:
        return a / b if b > 0 else 0.0

    result = {
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": safe_div(tp, tp + fp + fn),
    }
    if tn is not None:
        result.update(
            {
                "accuracy": safe_div(tp + tn, tn + fn + tp + fp),
                "balanced_accuracy": (safe_div(tp, tp + fn) + safe_div(tn, tn + fp)) / 2,
            }
        )
    if prefix is not None:
        result = {f"{prefix}_{k}": v for k, v in result.items()}
    return result


def compute_metrics(result: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    """Compute break-detection F1, overall accuracy, and cross-entropy loss for a `(logits, labels)` batch."""
    import torch

    logits, labels = result
    preds = np.argmax(logits, axis=2)
    mask = labels != -100
    logits_m, preds_m, labels_m = logits[mask], preds[mask], labels[mask]

    loss = torch.nn.functional.cross_entropy(
        torch.as_tensor(logits_m, dtype=torch.float32),
        torch.as_tensor(labels_m, dtype=torch.long),
        reduction="mean",
    )

    pred_pos = preds_m != 0
    label_pos = labels_m != 0
    tp = int(np.sum(pred_pos & label_pos))
    fp = int(np.sum(pred_pos & ~label_pos))
    fn = int(np.sum(~pred_pos & label_pos))
    tn = int(np.sum(~pred_pos & ~label_pos))

    return {
        **binary_metrics(fp, tp, fn, tn),
        "overall_accuracy": float((preds_m == labels_m).mean()) if labels_m.size else 0.0,
        "loss": float(loss.item()),
    }
