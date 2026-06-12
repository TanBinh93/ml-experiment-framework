from __future__ import annotations

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple


def load_classification_dataset(
    n_samples: int = 2000,
    n_features: int = 20,
    test_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """Create a synthetic binary classification dataset and return loaders."""
    features, labels = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.6),
        n_redundant=int(n_features * 0.2),
        n_classes=2,
        random_state=random_state,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    train_dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long())
    val_dataset = TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).long())

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
    )


def load_regression_dataset(
    n_samples: int = 2000,
    n_features: int = 10,
    test_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """Create a synthetic regression dataset and return loaders."""
    features, targets = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.8),
        noise=0.1,
        random_state=random_state,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        features, targets, test_size=test_size, random_state=random_state
    )

    train_dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float().unsqueeze(1))
    val_dataset = TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).float().unsqueeze(1))

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
    )
