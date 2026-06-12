from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlexp.training.losses import get_loss_fn
from mlexp.training.metrics import classification_metrics, regression_metrics
from mlexp.utils.checkpoint import save_checkpoint
from mlexp.utils.logger import CSVLogger
from mlexp.utils.seed import set_seed


class Trainer:
    """Trainer class for PyTorch experiments."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loss_fn = get_loss_fn(config.task)
        self.best_score = float("inf") if config.task == "regression" else 0.0
        self.best_checkpoint_path = Path(config.output_dir) / "best_model.pt"
        self.last_checkpoint_path = Path(config.output_dir) / "last_model.pt"
        self.summary_path = Path(config.output_dir) / "training_summary.json"
        self.metrics_path = Path(config.output_dir) / "metrics.csv"
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = CSVLogger(self.metrics_path)
        self.early_stop_counter = 0

    def prepare_model(self, model: nn.Module) -> nn.Module:
        set_seed(self.config.training.get("seed", 42))
        return model.to(self.device)

    def _run_epoch(self, model: nn.Module, loader: DataLoader, training: bool) -> tuple[float, dict[str, float]]:
        epoch_loss = 0.0
        predictions = []
        targets = []

        mode = model.train if training else model.eval
        mode()

        for inputs, labels in tqdm(loader, desc="Train" if training else "Valid", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            if training:
                self.optimizer.zero_grad()

            outputs = model(inputs)
            loss = self.loss_fn(outputs, labels)
            epoch_loss += float(loss.item()) * inputs.size(0)

            if training:
                loss.backward()
                self.optimizer.step()

            predictions.append(outputs.detach())
            targets.append(labels.detach())

        epoch_loss /= len(loader.dataset)
        predictions_tensor = torch.cat(predictions, dim=0)
        targets_tensor = torch.cat(targets, dim=0)

        metrics = classification_metrics(predictions_tensor, targets_tensor) if self.config.task == "classification" else regression_metrics(predictions_tensor, targets_tensor)
        return epoch_loss, metrics

    def train(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader) -> None:
        model = self.prepare_model(model)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.config.training.get("lr", 1e-3))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=2, factor=0.5, verbose=False)

        max_epochs = self.config.training.get("epochs", 10)
        patience = self.config.training.get("early_stopping", 3)

        history: list[dict[str, Any]] = []

        for epoch in range(1, max_epochs + 1):
            train_loss, train_metrics = self._run_epoch(model, train_loader, training=True)
            val_loss, val_metrics = self._run_epoch(model, val_loader, training=False)

            current_score = val_loss if self.config.task == "regression" else val_metrics["f1"]
            is_best = current_score < self.best_score if self.config.task == "regression" else current_score > self.best_score
            if is_best:
                self.best_score = current_score
                save_checkpoint(model, self.best_checkpoint_path)
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1

            save_checkpoint(model, self.last_checkpoint_path)
            scheduler.step(val_loss)

            epoch_data = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            history.append(epoch_data)
            self.logger.log(epoch_data)

            if self.early_stop_counter >= patience:
                break

        self._save_summary(history)

    def _save_summary(self, history: list[dict[str, Any]]) -> None:
        summary = {
            "experiment": self.config.name,
            "task": self.config.task,
            "epochs": len(history),
            "best_model": str(self.best_checkpoint_path),
            "last_model": str(self.last_checkpoint_path),
        }
        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
