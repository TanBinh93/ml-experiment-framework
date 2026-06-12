from __future__ import annotations

from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader
from typing import Tuple


def load_mnist_dataset(batch_size: int = 64, test_size: float = 0.2) -> Tuple[DataLoader, DataLoader]:
    """Load MNIST dataset and return train/validation loaders."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    train_dataset = datasets.MNIST(root="data/mnist", train=True, download=True, transform=transform)
    val_dataset = datasets.MNIST(root="data/mnist", train=False, download=True, transform=transform)

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
    )
