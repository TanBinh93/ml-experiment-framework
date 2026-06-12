from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score, r2_score


def classification_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    preds_labels = preds.argmax(dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()

    return {
        "accuracy": float(accuracy_score(targets_np, preds_labels)),
        "precision": float(precision_score(targets_np, preds_labels, zero_division=0)),
        "recall": float(recall_score(targets_np, preds_labels, zero_division=0)),
        "f1": float(f1_score(targets_np, preds_labels, zero_division=0)),
    }


def regression_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    preds_np = preds.cpu().numpy().flatten()
    targets_np = targets.cpu().numpy().flatten()

    mse = mean_squared_error(targets_np, preds_np)
    return {
        "mae": float(mean_absolute_error(targets_np, preds_np)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(targets_np, preds_np)),
    }
