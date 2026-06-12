from mlexp.config import load_config


def test_load_config():
    config = load_config("configs/classification_mlp.yaml")
    assert config.name == "classification_mlp"
    assert config.task == "classification"
    assert config.dataset == "synthetic"
    assert config.output_dir.endswith("classification_mlp")
