from __future__ import annotations

import torch
from torch import nn


def get_loss_fn(task: str) -> nn.Module:
    """Return a loss function for the given task."""
    if task == "classification":
        return nn.CrossEntropyLoss()
    if task == "regression":
        return nn.MSELoss()
    raise ValueError(f"Unsupported task for loss: {task}")
