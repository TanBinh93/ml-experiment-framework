import torch
from mlexp.models.mlp import MLP
from mlexp.models.cnn import SimpleCNN


def test_mlp_forward():
    model = MLP(input_dim=10, hidden_dims=[8, 4], output_dim=1)
    output = model(torch.randn(2, 10))
    assert output.shape == (2, 1)


def test_cnn_forward():
    model = SimpleCNN(num_classes=10)
    output = model(torch.randn(2, 1, 28, 28))
    assert output.shape == (2, 10)
