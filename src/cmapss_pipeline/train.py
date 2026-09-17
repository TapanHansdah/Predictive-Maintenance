"""Train and evaluate recurrent regressors using preprocessed FD001 arrays."""

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible recurrent-network training settings."""

    model_type: str = "lstm"
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 12
    seed: int = 42


class _RecurrentRegressor(nn.Module):
    """Predict remaining useful life with an LSTM or GRU encoder."""

    def __init__(
        self,
        model_type: str,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if model_type not in {"lstm", "gru"}:
            raise ValueError(f"Unsupported recurrent model type: {model_type}")
        self.model_type = model_type
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        recurrent_layer = nn.LSTM if model_type == "lstm" else nn.GRU
        self.recurrent = recurrent_layer(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        initial_state = inputs.new_zeros(
            self.num_layers, inputs.size(0), self.hidden_size
        )
        if self.model_type == "lstm":
            sequence_output, _ = self.recurrent(
                inputs, (initial_state, torch.zeros_like(initial_state))
            )
        else:
            sequence_output, _ = self.recurrent(inputs, initial_state)
        final_state = self.output_dropout(sequence_output[:, -1, :])
        return self.regression_head(final_state).squeeze(-1)


class LSTMRegressor(_RecurrentRegressor):
    """LSTM-based remaining-useful-life regressor."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(
            "lstm", input_size, hidden_size, num_layers, dropout
        )


class GRURegressor(_RecurrentRegressor):
    """GRU-based remaining-useful-life regressor."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(
            "gru", input_size, hidden_size, num_layers, dropout
        )


class _SingleEngineExport(nn.Module):
    """Provide fixed batch-one recurrent state for the C++ model signature."""

    def __init__(
        self, model: _RecurrentRegressor, target_mean: float, target_scale: float
    ) -> None:
        super().__init__()
        self.model = model
        self.target_mean = target_mean
        self.target_scale = target_scale

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        state_shape = (self.model.num_layers, 1, self.model.hidden_size)
        hidden_state = inputs.new_zeros(state_shape)
        if self.model.model_type == "lstm":
            cell_state = inputs.new_zeros(state_shape)
            sequence_output, _ = self.model.recurrent(
                inputs, (hidden_state, cell_state)
            )
        else:
            sequence_output, _ = self.model.recurrent(inputs, hidden_state)
        final_state = self.model.output_dropout(sequence_output[:, -1, :])
        normalized_prediction = self.model.regression_head(final_state).squeeze(-1)
        return (
            normalized_prediction * self.target_scale + self.target_mean
        ).clamp_min(0)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_data(
    arrays_path: Path, metadata_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and validate the preprocessor's arrays and feature metadata."""
    required_arrays = {
        "x_train",
        "y_train",
        "x_validation",
        "y_validation",
        "validation_engine_ids",
        "x_test",
        "y_test",
        "test_engine_ids",
    }
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Preprocessed arrays not found: {arrays_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Preprocessing metadata not found: {metadata_path}")

    with np.load(arrays_path, allow_pickle=False) as archive:
        missing = required_arrays.difference(archive.files)
        if missing:
            raise ValueError(f"Missing arrays in {arrays_path}: {sorted(missing)}")
        arrays = {name: archive[name].copy() for name in required_arrays}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for prefix in ("train", "validation", "test"):
        x_values = arrays[f"x_{prefix}"]
        y_values = arrays[f"y_{prefix}"]
        if x_values.ndim != 3 or x_values.shape[0] == 0:
            raise ValueError(f"x_{prefix} must be a non-empty 3D array")
        if y_values.ndim != 1 or len(y_values) != len(x_values):
            raise ValueError(f"y_{prefix} must have one label per input window")
        if not np.isfinite(x_values).all() or not np.isfinite(y_values).all():
            raise ValueError(f"{prefix} arrays contain non-finite values")
    if arrays["x_train"].shape[1:] != arrays["x_validation"].shape[1:]:
        raise ValueError("Training and validation window shapes do not match")
    if arrays["x_train"].shape[1:] != arrays["x_test"].shape[1:]:
        raise ValueError("Training and test window shapes do not match")
    if len(arrays["test_engine_ids"]) != len(arrays["x_test"]):
        raise ValueError("Test engine IDs must match the number of test windows")
    if len(arrays["validation_engine_ids"]) != len(arrays["x_validation"]):
        raise ValueError("Validation engine IDs must match the number of validation windows")

    feature_columns = metadata.get("feature_columns")
    if (
        not isinstance(feature_columns, list)
        or len(feature_columns) != arrays["x_train"].shape[2]
    ):
        raise ValueError("Feature metadata does not match the input feature count")
    return arrays, metadata


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics and the standard asymmetric NASA score."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError(
            "Actual and predicted labels must have the same non-empty shape"
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs must contain only finite values")

    error = predicted - actual
    exponent = np.where(error < 0, -error / 13.0, error / 10.0)
    nasa_score = np.expm1(np.minimum(exponent, 50.0)).sum()
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "nasa_score": float(nasa_score),
    }


def _predict(
    model: _RecurrentRegressor,
    x_values: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Generate normalized predictions in batches."""
    model.eval()
    predictions: list[np.ndarray] = []
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_values)),
        batch_size=batch_size,
        shuffle=False,
    )
    with torch.inference_mode():
        for (batch,) in loader:
            output = model(batch.to(device))
            predictions.append(output.cpu().numpy())
    return np.concatenate(predictions)


def _predict_rul(
    model: _RecurrentRegressor,
    x_values: np.ndarray,
    device: torch.device,
    batch_size: int,
    target_mean: float,
    target_scale: float,
) -> np.ndarray:
    """Convert normalized network outputs back to non-negative cycle counts."""
    normalized_predictions = _predict(model, x_values, device, batch_size)
    return np.maximum(normalized_predictions * target_scale + target_mean, 0)


def export_onnx(
    model: _RecurrentRegressor,
    output_path: Path,
    window_size: int,
    input_size: int,
    target_mean: float,
    target_scale: float,
) -> None:
    """Export a batch-one ONNX model for per-engine C++ inference."""
    model = model.to(torch.device("cpu")).eval()
    example_input = torch.zeros((1, window_size, input_size), dtype=torch.float32)
    torch.onnx.export(
        _SingleEngineExport(model, target_mean, target_scale),
        example_input,
        output_path,
        input_names=["sensor_windows"],
        output_names=["rul"],
        opset_version=17,
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(output_path))


def train_model(
    arrays: dict[str, np.ndarray],
    preprocessing_metadata: dict[str, Any],
    output_dir: Path,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | None = None,
    evaluate_test: bool = True,
    export_model: bool = True,
) -> dict[str, Any]:
    """Train with validation-based early stopping and save reusable artifacts."""
    if config.hidden_size < 1 or config.num_layers < 1:
        raise ValueError("Hidden size and recurrent layer count must be positive")
    if config.model_type not in {"lstm", "gru"}:
        raise ValueError(f"Unsupported recurrent model type: {config.model_type}")
    if config.batch_size < 1 or config.max_epochs < 1 or config.patience < 1:
        raise ValueError("Batch size, maximum epochs, and patience must be positive")
    if config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    if config.weight_decay < 0:
        raise ValueError("Weight decay cannot be negative")
    if not 0 <= config.dropout < 1:
        raise ValueError("Dropout must be in the range [0, 1)")

    set_seed(config.seed)
    selected_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    input_size = int(arrays["x_train"].shape[2])
    target_mean = float(np.mean(arrays["y_train"]))
    target_scale = float(np.std(arrays["y_train"]))
    if target_scale <= 0:
        raise ValueError("Training RUL labels must have a positive standard deviation")
    model_class = LSTMRegressor if config.model_type == "lstm" else GRURegressor
    model = model_class(
        input_size=input_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(selected_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_function = nn.MSELoss()

    train_dataset = TensorDataset(
        torch.from_numpy(arrays["x_train"]),
        torch.from_numpy(
            (arrays["y_train"] - target_mean) / target_scale
        ),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    best_validation_rmse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(selected_device)
            y_batch = y_batch.to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        normalized_validation_predictions = _predict(
            model,
            arrays["x_validation"],
            selected_device,
            config.batch_size,
        )
        validation_predictions = np.maximum(
            normalized_validation_predictions * target_scale + target_mean,
            0,
        )
        validation_metrics = calculate_metrics(
            arrays["y_validation"], validation_predictions
        )
        epoch_record: dict[str, float | int] = {
            "epoch": epoch,
            "train_normalized_mse": float(np.mean(batch_losses)),
            "validation_rmse": validation_metrics["rmse"],
            "validation_mae": validation_metrics["mae"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:03d}/{config.max_epochs} "
            f"train_normalized_mse={epoch_record['train_normalized_mse']:.4f} "
            f"val_rmse={validation_metrics['rmse']:.4f} "
            f"val_mae={validation_metrics['mae']:.4f}"
        )

        if validation_metrics["rmse"] < best_validation_rmse:
            best_validation_rmse = validation_metrics["rmse"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "model_type": config.model_type,
                        "input_size": input_size,
                        "hidden_size": config.hidden_size,
                        "num_layers": config.num_layers,
                        "dropout": config.dropout,
                    },
                    "training_config": asdict(config),
                    "preprocessing_metadata": preprocessing_metadata,
                    "target_mean": target_mean,
                    "target_scale": target_scale,
                    "best_epoch": best_epoch,
                    "best_validation_rmse": best_validation_rmse,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    checkpoint = torch.load(
        checkpoint_path, map_location=selected_device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_predictions = _predict_rul(
        model,
        arrays["x_validation"],
        selected_device,
        config.batch_size,
        target_mean,
        target_scale,
    )
    if evaluate_test:
        test_predictions = _predict_rul(
            model,
            arrays["x_test"],
            selected_device,
            config.batch_size,
            target_mean,
            target_scale,
        )
    if export_model:
        export_onnx(
            model,
            output_dir / "best_model.onnx",
            int(arrays["x_train"].shape[1]),
            input_size,
            target_mean,
            target_scale,
        )
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(preprocessing_metadata, indent=2) + "\n", encoding="utf-8"
    )
    metrics: dict[str, Any] = {
        "best_epoch": best_epoch,
        "validation": calculate_metrics(
            arrays["y_validation"], validation_predictions
        ),
        "device": str(selected_device),
        "training_config": asdict(config),
    }
    if evaluate_test:
        metrics["test"] = calculate_metrics(arrays["y_test"], test_predictions)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as history_file:
        writer = csv.DictWriter(history_file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    with (output_dir / "validation_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as predictions_file:
        writer = csv.writer(predictions_file)
        writer.writerow(["engine_id", "actual_rul", "predicted_rul"])
        writer.writerows(
            zip(
                arrays["validation_engine_ids"],
                arrays["y_validation"],
                validation_predictions,
            )
        )
    if evaluate_test:
        with (output_dir / "test_predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as predictions_file:
            writer = csv.writer(predictions_file)
            writer.writerow(["engine_id", "actual_rul", "predicted_rul"])
            writer.writerows(
                zip(
                    arrays["test_engine_ids"],
                    arrays["y_test"],
                    test_predictions,
                )
            )
    return metrics


def tune_and_train(
    arrays: dict[str, np.ndarray],
    preprocessing_metadata: dict[str, Any],
    output_dir: Path,
    base_config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Compare LSTM and GRU variants using validation, then test the winner."""
    architectures = [
        ("lstm_32x1_d02", "lstm", 32, 1, 0.2, 0.001),
        ("lstm_32x1_d035", "lstm", 32, 1, 0.35, 0.001),
        ("lstm_64x1_d03", "lstm", 64, 1, 0.3, 0.001),
        ("lstm_32x2_d03", "lstm", 32, 2, 0.3, 0.001),
        ("lstm_64x2_d02", "lstm", 64, 2, 0.2, 0.001),
        ("gru_32x1_d02", "gru", 32, 1, 0.2, 0.001),
        ("gru_64x1_d03", "gru", 64, 1, 0.3, 0.001),
        ("gru_32x2_d03", "gru", 32, 2, 0.3, 0.001),
    ]
    baseline_prediction = np.full(
        arrays["y_validation"].shape,
        float(np.mean(arrays["y_train"])),
        dtype=np.float32,
    )
    tuning_results: dict[str, Any] = {
        "selection_metric": "validation RMSE on simulated truncated engine windows",
        "training_mean_baseline": calculate_metrics(
            arrays["y_validation"], baseline_prediction
        ),
        "trials": [],
    }

    for (
        name,
        model_type,
        hidden_size,
        num_layers,
        dropout,
        learning_rate,
    ) in architectures:
        config = TrainingConfig(
            model_type=model_type,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=base_config.weight_decay,
            batch_size=base_config.batch_size,
            max_epochs=base_config.max_epochs,
            patience=base_config.patience,
            seed=base_config.seed,
        )
        print(f"\n=== Tuning {name} ===")
        metrics = train_model(
            arrays,
            preprocessing_metadata,
            output_dir / "trials" / name,
            config,
            evaluate_test=False,
            export_model=False,
        )
        tuning_results["trials"].append(
            {
                "name": name,
                "validation": metrics["validation"],
                "training_config": asdict(config),
            }
        )

    best_trial = min(
        tuning_results["trials"],
        key=lambda trial: trial["validation"]["rmse"],
    )
    selected_config = TrainingConfig(**best_trial["training_config"])
    print(
        f"\nSelected {best_trial['name']} by validation RMSE "
        f"({best_trial['validation']['rmse']:.4f}); evaluating official test once."
    )
    final_metrics = train_model(
        arrays,
        preprocessing_metadata,
        output_dir,
        selected_config,
        evaluate_test=True,
        export_model=True,
    )
    tuning_results["selected_trial"] = best_trial["name"]
    tuning_results["selected_validation"] = best_trial["validation"]
    (output_dir / "tuning_results.json").write_text(
        json.dumps(tuning_results, indent=2) + "\n", encoding="utf-8"
    )
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Compare LSTM/GRU variants on validation before final test evaluation",
    )
    arguments = parser.parse_args()

    arrays, metadata = load_training_data(arguments.arrays, arguments.metadata)
    config = TrainingConfig(
        model_type=arguments.model_type,
        hidden_size=arguments.hidden_size,
        num_layers=arguments.num_layers,
        dropout=arguments.dropout,
        learning_rate=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
        batch_size=arguments.batch_size,
        max_epochs=arguments.max_epochs,
        patience=arguments.patience,
        seed=arguments.seed,
    )
    if arguments.tune:
        metrics = tune_and_train(arrays, metadata, arguments.output_dir, config)
    else:
        metrics = train_model(arrays, metadata, arguments.output_dir, config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
