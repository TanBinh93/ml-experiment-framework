from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Simple feed-forward MLP for tabular data."""

    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, activation: str = "relu") -> None:
        super().__init__()
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh}
        activation_cls = activations.get(activation, nn.ReLU)

        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(activation_cls())
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
