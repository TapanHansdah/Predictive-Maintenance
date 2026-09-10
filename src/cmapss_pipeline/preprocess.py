"""Leakage-aware preprocessing for C-MAPSS FD001."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from cmapss_pipeline.data import FEATURE_COLUMNS, SENSOR_COLUMNS, load_fd001


def add_rul_targets(frame: pd.DataFrame, rul_cap: int) -> pd.DataFrame:
    """Add capped remaining-cycle targets to complete run-to-failure engines."""
    if rul_cap < 1:
        raise ValueError("RUL cap must be a positive integer")
    result = frame.copy()
    max_cycles = result.groupby("unit_id")["cycle"].transform("max")
    result["rul"] = (max_cycles - result["cycle"]).clip(upper=rul_cap)
    return result


def split_engine_ids(
    engine_ids: list[int], validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split distinct engine IDs deterministically, keeping engines intact."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    if len(engine_ids) < 2:
        raise ValueError("At least two training engines are required for a split")

    shuffled = np.asarray(sorted(engine_ids), dtype=np.int64)
    np.random.default_rng(seed).shuffle(shuffled)
    validation_count = min(
        len(shuffled) - 1,
        max(1, int(round(len(shuffled) * validation_fraction))),
    )
    validation_ids = sorted(shuffled[:validation_count].tolist())
    training_ids = sorted(shuffled[validation_count:].tolist())
    return training_ids, validation_ids


def build_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
    target_column: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Create one trailing window per row (or one final window per engine)."""
    if window_size < 1:
        raise ValueError("Window size must be a positive integer")
    if frame.empty:
        raise ValueError("Cannot create windows from an empty dataframe")

    windows: list[np.ndarray] = []
    targets: list[float] = []
    engine_ids: list[int] = []
    ordered = frame.sort_values(["unit_id", "cycle"])
    for engine_id, group in ordered.groupby("unit_id", sort=True):
        values = group[feature_columns].to_numpy(dtype=np.float32)

        if target_column is None:
            window = values[-window_size:]
            if len(window) < window_size:
                padding = np.repeat(window[:1], window_size - len(window), axis=0)
                window = np.concatenate((padding, window), axis=0)
            windows.append(window)
            engine_ids.append(int(engine_id))
            continue

        target_values = group[target_column].to_numpy(dtype=np.float32)
        for end_index in range(len(values)):
            start_index = max(0, end_index + 1 - window_size)
            window = values[start_index : end_index + 1]
            if len(window) < window_size:
                padding = np.repeat(window[:1], window_size - len(window), axis=0)
                window = np.concatenate((padding, window), axis=0)
            windows.append(window)
            targets.append(float(target_values[end_index]))
            engine_ids.append(int(engine_id))

    x_values = np.stack(windows).astype(np.float32)
    y_values = (
        np.asarray(targets, dtype=np.float32) if target_column is not None else None
    )
    return x_values, y_values, np.asarray(engine_ids, dtype=np.int64)


def build_censored_validation_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
    rul_cap: int,
    samples_per_engine: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create held-out windows ending before each validation engine fails."""
    if window_size < 1 or rul_cap < 1 or samples_per_engine < 1:
        raise ValueError("Window size, RUL cap, and samples per engine must be positive")
    if frame.empty:
        raise ValueError("Cannot create validation windows from an empty dataframe")

    rng = np.random.default_rng(seed)
    windows: list[np.ndarray] = []
    targets: list[float] = []
    engine_ids: list[int] = []
    ordered = frame.sort_values(["unit_id", "cycle"])
    for engine_id, group in ordered.groupby("unit_id", sort=True):
        values = group[feature_columns].to_numpy(dtype=np.float32)
        cycles = group["cycle"].to_numpy(dtype=np.int64)
        remaining_cycles = cycles[-1] - cycles
        eligible_indices = np.flatnonzero(
            (remaining_cycles >= 1)
            & (remaining_cycles <= rul_cap)
            & (np.arange(1, len(values) + 1) >= window_size)
        )
        if eligible_indices.size == 0:
            raise ValueError(
                f"Engine {engine_id} has no eligible pre-failure validation window"
            )

        selected_indices = rng.choice(
            eligible_indices,
            size=samples_per_engine,
            replace=eligible_indices.size < samples_per_engine,
        )
        for end_index in selected_indices:
            start_index = end_index + 1 - window_size
            windows.append(values[start_index : end_index + 1])
            targets.append(float(remaining_cycles[end_index]))
            engine_ids.append(int(engine_id))

    return (
        np.stack(windows).astype(np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(engine_ids, dtype=np.int64),
    )


def prepare_arrays(
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_rul: pd.Series,
    window_size: int,
    rul_cap: int,
    validation_fraction: float,
    seed: int,
    validation_samples_per_engine: int = 5,
) -> tuple[dict[str, np.ndarray], dict]:
    """Build train/validation/test windows with training-only feature scaling."""
    training_ids, validation_ids = split_engine_ids(
        train["unit_id"].unique().tolist(), validation_fraction, seed
    )
    labeled_train = add_rul_targets(train, rul_cap)
    training_frame = labeled_train[labeled_train["unit_id"].isin(training_ids)]
    sensor_columns = [
        column for column in SENSOR_COLUMNS if training_frame[column].nunique() > 1
    ]
    feature_columns = [
        column for column in FEATURE_COLUMNS if column not in SENSOR_COLUMNS or column in sensor_columns
    ]
    if not feature_columns:
        raise ValueError("No non-constant feature columns remain")

    scaler = StandardScaler()
    scaler.fit(
        labeled_train.loc[
            labeled_train["unit_id"].isin(training_ids), feature_columns
        ]
    )

    scaled_train = labeled_train.copy()
    scaled_test = test.copy()
    scaled_train[feature_columns] = scaler.transform(labeled_train[feature_columns])
    scaled_test[feature_columns] = scaler.transform(test[feature_columns])

    scaled_training_frame = scaled_train[scaled_train["unit_id"].isin(training_ids)]
    validation_frame = scaled_train[scaled_train["unit_id"].isin(validation_ids)]
    x_train, y_train, _ = build_windows(
        scaled_training_frame, feature_columns, window_size, "rul"
    )
    x_validation, y_validation, validation_engine_ids = (
        build_censored_validation_windows(
            validation_frame,
            feature_columns,
            window_size,
            rul_cap,
            validation_samples_per_engine,
            seed,
        )
    )
    x_test, _, test_engine_ids = build_windows(
        scaled_test, feature_columns, window_size
    )
    if len(test_engine_ids) != len(test_rul):
        raise ValueError("Test engine count does not match the provided RUL labels")

    arrays = {
        "x_train": x_train,
        "y_train": y_train,
        "x_validation": x_validation,
        "y_validation": y_validation,
        "validation_engine_ids": validation_engine_ids,
        "x_test": x_test,
        "y_test": test_rul.to_numpy(dtype=np.float32),
        "test_engine_ids": test_engine_ids,
    }
    metadata = {
        "subset": "FD001",
        "window_size": window_size,
        "rul_cap": rul_cap,
        "validation_fraction": validation_fraction,
        "validation_samples_per_engine": validation_samples_per_engine,
        "seed": seed,
        "training_engine_ids": training_ids,
        "validation_engine_ids": validation_ids,
        "feature_columns": feature_columns,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "train_windows": int(len(x_train)),
        "validation_windows": int(len(x_validation)),
        "validation_engines": len(validation_ids),
        "test_engines": int(len(x_test)),
    }
    return arrays, metadata


def preprocess(
    data_dir: Path,
    output_path: Path,
    metadata_path: Path,
    window_size: int = 30,
    rul_cap: int = 125,
    validation_fraction: float = 0.2,
    seed: int = 42,
    validation_samples_per_engine: int = 5,
) -> dict:
    """Run FD001 preprocessing and save compressed arrays and metadata."""
    train, test, test_rul = load_fd001(data_dir)
    arrays, metadata = prepare_arrays(
        train,
        test,
        test_rul,
        window_size,
        rul_cap,
        validation_fraction,
        seed,
        validation_samples_per_engine,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--rul-cap", type=int, default=125)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-samples-per-engine", type=int, default=5)
    arguments = parser.parse_args()

    metadata = preprocess(
        arguments.data_dir,
        arguments.output,
        arguments.metadata,
        arguments.window_size,
        arguments.rul_cap,
        arguments.validation_fraction,
        arguments.seed,
        arguments.validation_samples_per_engine,
    )
    print(
        f"Preprocessing complete: {metadata['train_windows']} training windows, "
        f"{metadata['validation_windows']} validation windows, "
        f"{metadata['test_engines']} test engines."
    )


if __name__ == "__main__":
    main()
