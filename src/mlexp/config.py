import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str
    task: str
    dataset: str
    dataset_params: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    output_dir: str = "outputs"


def load_config(path: str) -> ExperimentConfig:
    """Load YAML experiment configuration from file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)

    if not isinstance(raw_config, dict):
        raise ValueError("Config file must contain a YAML mapping.")

    default_output = raw_config.get("output_dir", "outputs")
    raw_config["output_dir"] = os.path.join(default_output, raw_config.get("name", "experiment"))

    return ExperimentConfig(
        name=raw_config["name"],
        task=raw_config["task"],
        dataset=raw_config["dataset"],
        dataset_params=raw_config.get("dataset_params", {}),
        model=raw_config.get("model", {}),
        training=raw_config.get("training", {}),
        output_dir=raw_config["output_dir"],
    )
