from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt


def read_metrics(path: Path) -> List[dict[str, float]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [ {k: float(v) for k, v in row.items()} for row in reader ]


def plot_curves(metrics: List[dict[str, float]], output_dir: Path) -> None:
    epochs = [row["epoch"] for row in metrics]
    train_loss = [row["train_loss"] for row in metrics]
    val_loss = [row["val_loss"] for row in metrics]

    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    classification_keys = [k for k in metrics[0].keys() if k.startswith("val_") and k not in {"val_loss"}]
    if classification_keys:
        plt.figure()
        for key in classification_keys:
            plt.plot(epochs, [row[key] for row in metrics], label=key)
        plt.xlabel("Epoch")
        plt.ylabel("Metric")
        plt.title("Validation Metrics")
        plt.legend()
        plt.grid(True)
        plt.savefig(output_dir / "metrics_curve.png")
        plt.close()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Plot metrics curves from CSV file.")
    parser.add_argument("--metrics", required=True, help="Path to metrics CSV file")
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    metrics = read_metrics(metrics_path)
    output_dir = metrics_path.parent / "figures"
    plot_curves(metrics, output_dir)
    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
