# ML Experiment Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-brightgreen)](https://pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-blueviolet)](LICENSE)

A professional, reusable machine learning experiment framework built with Python and PyTorch. This repository demonstrates a clean engineering approach for synthetic and public dataset experiments, including classification, regression, and image modeling.

## Why this project exists

This repository is designed to showcase strong software engineering skills for AI/R&D roles. It focuses on clear experiment configuration, reproducible training, modular design, and recruiter-friendly documentation.

## Features

- YAML-based experiment configuration
- Reproducible training with deterministic seeds
- PyTorch training loop with train/validation phases
- Classification and regression tasks
- MLP for tabular synthetic data
- CNN for MNIST image classification
- Metrics: accuracy, precision, recall, F1, MAE, MSE, RMSE, R2
- Checkpointing for best and last models
- CSV logging of epoch losses and metrics
- Automatic CPU/GPU device selection
- Early stopping support
- Clear error handling with typed Python code

## Repository structure

```
ml-experiment-framework/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
├── src/
│   └── mlexp/
├── scripts/
├── tests/
└── docs/
    └── figures/
```

## Installation

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quick start

Train a synthetic classification model:

```bash
python scripts/train.py --config configs/classification_mlp.yaml
```

Train a synthetic regression model:

```bash
python scripts/train.py --config configs/regression_mlp.yaml
```

Train a CNN on MNIST:

```bash
python scripts/train.py --config configs/image_cnn_mnist.yaml
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --checkpoint outputs/classification_mlp/best_model.pt --config configs/classification_mlp.yaml
```

Plot training curves:

```bash
python scripts/plot_metrics.py --metrics outputs/classification_mlp/metrics.csv
```

## Example outputs

- `outputs/<experiment_name>/metrics.csv`
- `outputs/<experiment_name>/best_model.pt`
- `outputs/<experiment_name>/last_model.pt`
- `outputs/<experiment_name>/training_summary.json`
- `outputs/<experiment_name>/figures/loss_curve.png`
- `outputs/<experiment_name>/figures/metrics_curve.png`

## Example metrics table

| Metric | Description | Sample value |
| --- | --- | --- |
| accuracy | Classification accuracy on validation set | 0.92 |
| f1 | Classification F1 score | 0.91 |
| mae | Regression mean absolute error | 0.05 |
| rmse | Regression root mean squared error | 0.07 |

## Screenshots

![Loss Curve](docs/figures/loss_curve_example.png)

![Metrics Curve](docs/figures/metrics_curve_example.png)

## What this project demonstrates

- Modular experiment pipelines for rapid iteration
- Best practices in configuration, logging, and checkpointing
- Support for both tabular and image-based machine learning
- Clear separation of dataset, model, training, and evaluation logic
- Recruiter-friendly code organization for AI/ML engineering roles



## Future improvements

- Add support for additional datasets and model backbones
- Add hyperparameter search and experiment tracking
- Support multi-GPU distributed training
- Add more visualization and reporting tools

---
