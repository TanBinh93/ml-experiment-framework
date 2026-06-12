import torch
from mlexp.datasets.synthetic import load_classification_dataset, load_regression_dataset


def test_synthetic_classification_dataset():
    train_loader, val_loader = load_classification_dataset(n_samples=100, n_features=10, batch_size=16)
    batch = next(iter(train_loader))
    assert isinstance(batch[0], torch.Tensor)
    assert batch[0].shape[1] == 10


def test_synthetic_regression_dataset():
    train_loader, val_loader = load_regression_dataset(n_samples=100, n_features=5, batch_size=16)
    batch = next(iter(train_loader))
    assert isinstance(batch[1], torch.Tensor)
    assert batch[1].shape[1] == 1
