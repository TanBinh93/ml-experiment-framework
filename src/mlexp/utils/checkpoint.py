from __future__ import annotations

from pathlib import Path
from torch import nn
import torch


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Save model checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
