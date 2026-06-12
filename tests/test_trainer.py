import torch
from mlexp.config import load_config
from mlexp.models.mlp import MLP
from mlexp.training.trainer import Trainer
from mlexp.datasets.synthetic import load_classification_dataset


def test_trainer_runs_one_epoch(tmp_path):
    config = load_config("configs/classification_mlp.yaml")
    config.output_dir = str(tmp_path / "outputs")
    trainer = Trainer(config)
    model = MLP(input_dim=20, hidden_dims=[32], output_dim=2)
    train_loader, val_loader = load_classification_dataset(n_samples=100, n_features=20, batch_size=16)
    trainer.train(model, train_loader, val_loader)
    assert (tmp_path / "outputs" / "best_model.pt").exists()
    assert (tmp_path / "outputs" / "last_model.pt").exists()
