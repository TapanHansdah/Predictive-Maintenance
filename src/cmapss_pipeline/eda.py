"""Command-line exploratory analysis for the C-MAPSS FD001 subset."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cmapss_pipeline.data import FEATURE_COLUMNS, SENSOR_COLUMNS, load_fd001


def build_summary(train, test, test_rul) -> dict:
    """Create compact dataset and sensor quality statistics."""
    constant_sensors = [
        column for column in SENSOR_COLUMNS if train[column].nunique() <= 1
    ]
    return {
        "subset": "FD001",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_engines": int(train["unit_id"].nunique()),
        "test_engines": int(test["unit_id"].nunique()),
        "train_cycle_range": [
            int(train["cycle"].min()),
            int(train["cycle"].max()),
        ],
        "test_rul_range": [int(test_rul.min()), int(test_rul.max())],
        "missing_values": {
            "train": int(train.isna().sum().sum()),
            "test": int(test.isna().sum().sum()),
        },
        "constant_sensors_in_training": constant_sensors,
        "feature_columns": FEATURE_COLUMNS,
    }


def write_eda(data_dir: Path, output_dir: Path) -> dict:
    """Validate FD001 input data and save summary statistics and diagnostic plots."""
    train, test, test_rul = load_fd001(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(train, test, test_rul)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    train_lengths = train.groupby("unit_id")["cycle"].max()
    test_lengths = test.groupby("unit_id")["cycle"].max()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(train_lengths, bins=20, alpha=0.75, label="Train engines")
    axis.hist(test_lengths, bins=20, alpha=0.75, label="Test engines")
    axis.set(title="Trajectory length by engine", xlabel="Observed cycles", ylabel="Engines")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "trajectory_lengths.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(5, 5, figsize=(16, 13))
    for axis, sensor in zip(axes.flat, SENSOR_COLUMNS):
        axis.hist(train[sensor], bins=30, color="#2878B5")
        axis.set_title(sensor)
        axis.tick_params(labelsize=7)
    axes.flat[-1].set_visible(False)
    figure.suptitle("Training sensor distributions")
    figure.tight_layout()
    figure.savefig(output_dir / "sensor_distributions.png", dpi=150)
    plt.close(figure)

    correlation = train[FEATURE_COLUMNS].corr()
    figure, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(np.arange(len(FEATURE_COLUMNS)), FEATURE_COLUMNS, rotation=90)
    axis.set_yticks(np.arange(len(FEATURE_COLUMNS)), FEATURE_COLUMNS)
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    axis.set_title("Training feature correlation")
    figure.tight_layout()
    figure.savefig(output_dir / "feature_correlations.png", dpi=150)
    plt.close(figure)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()

    summary = write_eda(arguments.data_dir, arguments.output_dir)
    print(
        f"EDA complete: {summary['train_engines']} train engines, "
        f"{summary['test_engines']} test engines. "
        f"Reports saved to {arguments.output_dir}"
    )


if __name__ == "__main__":
    main()
