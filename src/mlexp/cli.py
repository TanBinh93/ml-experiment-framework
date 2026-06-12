from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from mlexp.config import load_config
from mlexp.datasets import load_classification_dataset, load_regression_dataset, load_mnist_dataset
from mlexp.models import MLP, SimpleCNN
from mlexp.training.trainer import Trainer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML experiment CLI")
    parser.add_argument("--config", required=True, help="Path to YAML configuration file")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint to evaluate")
    return parser.parse_args()


def build_model(config: Any) -> torch.nn.Module:
    if config.task == "classification" and config.dataset == "synthetic":
        return MLP(
            input_dim=config.model.get("input_dim", 20),
            hidden_dims=config.model.get("hidden_dims", [64, 32]),
            output_dim=2,
            activation=config.model.get("activation", "relu"),
        )

    if config.task == "regression" and config.dataset == "synthetic":
        return MLP(
            input_dim=config.model.get("input_dim", 10),
            hidden_dims=config.model.get("hidden_dims", [64, 32]),
            output_dim=1,
            activation=config.model.get("activation", "relu"),
        )

    if config.task == "classification" and config.dataset == "mnist":
        return SimpleCNN(num_classes=config.model.get("num_classes", 10))

    raise ValueError(f"Unsupported config task/dataset combination: {config.task}/{config.dataset}")


def build_data_loaders(config: Any) -> tuple[Any, Any]:
    batch_size = config.training.get("batch_size", 64)
    if config.task == "classification" and config.dataset == "synthetic":
        return load_classification_dataset(
            n_samples=config.dataset_params.get("n_samples", 2000),
            n_features=config.dataset_params.get("n_features", 20),
            test_size=config.dataset_params.get("test_size", 0.2),
            random_state=config.training.get("seed", 42),
            batch_size=batch_size,
        )

    if config.task == "regression" and config.dataset == "synthetic":
        return load_regression_dataset(
            n_samples=config.dataset_params.get("n_samples", 2000),
            n_features=config.dataset_params.get("n_features", 10),
            test_size=config.dataset_params.get("test_size", 0.2),
            random_state=config.training.get("seed", 42),
            batch_size=batch_size,
        )

    if config.task == "classification" and config.dataset == "mnist":
        return load_mnist_dataset(batch_size=batch_size)

    raise ValueError(f"Unsupported config task/dataset combination: {config.task}/{config.dataset}")


def evaluate(model: torch.nn.Module, checkpoint_path: str, config: Any) -> None:
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

    model.load_state_dict(torch.load(checkpoint_file, map_location="cpu"))
    trainer = Trainer(config)
    model = trainer.prepare_model(model)
    train_loader, val_loader = build_data_loaders(config)
    val_loss, val_metrics = trainer._run_epoch(model, val_loader, training=False)
    print(f"Validation loss: {val_loss:.4f}")
    print("Validation metrics:")
    for key, value in val_metrics.items():
        print(f"  {key}: {value:.4f}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model = build_model(config)

    if args.checkpoint:
        evaluate(model, args.checkpoint, config)
    else:
        train_loader, val_loader = build_data_loaders(config)
        trainer = Trainer(config)
        trainer.train(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
