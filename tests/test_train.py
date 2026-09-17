import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch

from cmapss_pipeline.train import (
    GRURegressor,
    LSTMRegressor,
    TrainingConfig,
    calculate_metrics,
    export_onnx,
    load_training_data,
    train_model,
)


class TrainingTests(unittest.TestCase):
    def test_one_layer_lstm_applies_configured_dropout(self):
        model = LSTMRegressor(
            input_size=3,
            hidden_size=8,
            num_layers=1,
            dropout=0.5,
        )
        model.train()
        inputs = torch.ones((8, 4, 3))

        torch.manual_seed(1)
        first_output = model(inputs)
        torch.manual_seed(2)
        second_output = model(inputs)

        self.assertFalse(torch.equal(first_output, second_output))

    def test_gru_exports_onnx_with_cycle_scale_embedded(self):
        model = GRURegressor(
            input_size=3,
            hidden_size=4,
            num_layers=1,
            dropout=0.2,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "gru.onnx"
            export_onnx(model, output_path, 4, 3, 80.0, 25.0)

            onnx_model = onnx.load(output_path)
            input_dimensions = onnx_model.graph.input[
                0
            ].type.tensor_type.shape.dim
            self.assertEqual(
                [dimension.dim_value for dimension in input_dimensions],
                [1, 4, 3],
            )

    def test_metrics_calculate_regression_and_asymmetric_score(self):
        metrics = calculate_metrics(
            np.asarray([10.0, 10.0]),
            np.asarray([0.0, 20.0]),
        )

        self.assertAlmostEqual(metrics["rmse"], 10.0)
        self.assertAlmostEqual(metrics["mae"], 10.0)
        self.assertGreater(metrics["nasa_score"], 0.0)

    def test_load_training_data_rejects_mismatched_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays_path = root / "arrays.npz"
            metadata_path = root / "metadata.json"
            np.savez(
                arrays_path,
                x_train=np.zeros((2, 3, 4), dtype=np.float32),
                y_train=np.zeros(2, dtype=np.float32),
                x_validation=np.zeros((1, 3, 4), dtype=np.float32),
                y_validation=np.zeros(1, dtype=np.float32),
                validation_engine_ids=np.asarray([1]),
                x_test=np.zeros((1, 3, 4), dtype=np.float32),
                y_test=np.zeros(1, dtype=np.float32),
                test_engine_ids=np.asarray([1]),
            )
            metadata_path.write_text('{"feature_columns": ["one"]}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Feature metadata"):
                load_training_data(arrays_path, metadata_path)

    def test_training_saves_best_checkpoint_and_test_outputs(self):
        rng = np.random.default_rng(7)
        arrays = {
            "x_train": rng.normal(size=(8, 4, 3)).astype(np.float32),
            "y_train": rng.uniform(0, 20, size=8).astype(np.float32),
            "x_validation": rng.normal(size=(4, 4, 3)).astype(np.float32),
            "y_validation": rng.uniform(0, 20, size=4).astype(np.float32),
            "validation_engine_ids": np.asarray([3, 3, 5, 5], dtype=np.int64),
            "x_test": rng.normal(size=(2, 4, 3)).astype(np.float32),
            "y_test": np.asarray([10, 15], dtype=np.float32),
            "test_engine_ids": np.asarray([1, 2], dtype=np.int64),
        }
        preprocessing_metadata = {
            "feature_columns": ["sensor_a", "sensor_b", "sensor_c"]
        }

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "artifacts"
            metrics = train_model(
                arrays,
                preprocessing_metadata,
                output_dir,
                TrainingConfig(
                    hidden_size=4,
                    num_layers=1,
                    dropout=0.0,
                    batch_size=4,
                    max_epochs=1,
                    patience=1,
                ),
                device=torch.device("cpu"),
            )

            self.assertEqual(metrics["best_epoch"], 1)
            self.assertTrue((output_dir / "best_model.pt").is_file())
            self.assertTrue((output_dir / "best_model.onnx").is_file())
            self.assertTrue((output_dir / "metrics.json").is_file())
            self.assertTrue((output_dir / "training_history.csv").is_file())
            self.assertTrue((output_dir / "test_predictions.csv").is_file())
            self.assertTrue(
                (output_dir / "preprocessing_metadata.json").is_file()
            )
            onnx_model = onnx.load(output_dir / "best_model.onnx")
            input_dimensions = onnx_model.graph.input[
                0
            ].type.tensor_type.shape.dim
            self.assertEqual(
                [dimension.dim_value for dimension in input_dimensions],
                [1, 4, 3],
            )
            checkpoint = torch.load(
                output_dir / "best_model.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(
                checkpoint["preprocessing_metadata"], preprocessing_metadata
            )
            self.assertAlmostEqual(
                checkpoint["best_validation_rmse"],
                metrics["validation"]["rmse"],
            )
            self.assertAlmostEqual(
                checkpoint["target_mean"], float(arrays["y_train"].mean())
            )


if __name__ == "__main__":
    unittest.main()
