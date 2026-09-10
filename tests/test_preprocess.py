import unittest

import numpy as np
import pandas as pd

from cmapss_pipeline.data import CMAPSS_COLUMNS
from cmapss_pipeline.preprocess import (
    add_rul_targets,
    build_censored_validation_windows,
    build_windows,
    prepare_arrays,
    split_engine_ids,
)


class PreprocessTests(unittest.TestCase):
    def test_rul_targets_are_capped_per_engine(self):
        frame = pd.DataFrame(
            {"unit_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]}
        )

        result = add_rul_targets(frame, rul_cap=1)

        self.assertEqual(result["rul"].tolist(), [1, 1, 0, 1, 0])

    def test_engine_split_is_reproducible_and_disjoint(self):
        train_ids, validation_ids = split_engine_ids(
            list(range(1, 11)), validation_fraction=0.2, seed=42
        )
        train_ids_again, validation_ids_again = split_engine_ids(
            list(range(1, 11)), validation_fraction=0.2, seed=42
        )

        self.assertEqual((train_ids, validation_ids), (train_ids_again, validation_ids_again))
        self.assertFalse(set(train_ids) & set(validation_ids))
        self.assertEqual(set(train_ids) | set(validation_ids), set(range(1, 11)))

    def test_windows_are_trailing_and_short_engines_are_left_padded(self):
        frame = pd.DataFrame(
            {
                "unit_id": [1, 1, 1, 2],
                "cycle": [1, 2, 3, 1],
                "value": [10.0, 20.0, 30.0, 7.0],
                "rul": [2, 1, 0, 0],
            }
        )

        windows, targets, engine_ids = build_windows(
            frame, ["value"], window_size=2, target_column="rul"
        )

        np.testing.assert_allclose(
            windows[:, :, 0],
            [[10.0, 10.0], [10.0, 20.0], [20.0, 30.0], [7.0, 7.0]],
        )
        np.testing.assert_allclose(targets, [2.0, 1.0, 0.0, 0.0])
        np.testing.assert_array_equal(engine_ids, [1, 1, 1, 2])

    def test_validation_windows_are_truncated_before_failure(self):
        frame = pd.DataFrame(
            {
                "unit_id": [7] * 6,
                "cycle": [1, 2, 3, 4, 5, 6],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )

        windows, targets, engine_ids = build_censored_validation_windows(
            frame,
            ["value"],
            window_size=3,
            rul_cap=5,
            samples_per_engine=5,
            seed=42,
        )

        self.assertEqual(windows.shape, (5, 3, 1))
        self.assertTrue(np.all(targets >= 1))
        self.assertTrue(np.all(targets <= 3))
        np.testing.assert_array_equal(engine_ids, [7] * 5)
        np.testing.assert_allclose(windows[:, -1, 0] + targets, 6.0)

    def test_preparation_fits_scaler_on_training_engines_only(self):
        rows = []
        for engine_id in range(1, 5):
            for cycle in range(1, 4):
                row = {column: 0.0 for column in CMAPSS_COLUMNS}
                row["unit_id"] = engine_id
                row["cycle"] = cycle
                row["sensor_1"] = engine_id * 10 + cycle
                rows.append(row)
        train = pd.DataFrame(rows, columns=CMAPSS_COLUMNS)

        test_rows = []
        for engine_id in range(1, 3):
            for cycle in range(1, 3):
                row = {column: 0.0 for column in CMAPSS_COLUMNS}
                row["unit_id"] = engine_id
                row["cycle"] = cycle
                row["sensor_1"] = 100 + engine_id * 10 + cycle
                test_rows.append(row)
        test = pd.DataFrame(test_rows, columns=CMAPSS_COLUMNS)
        test_rul = pd.Series([150, 5])

        arrays, metadata = prepare_arrays(
            train,
            test,
            test_rul,
            window_size=2,
            rul_cap=2,
            validation_fraction=0.25,
            seed=42,
        )

        training_values = train.loc[
            train["unit_id"].isin(metadata["training_engine_ids"]), "sensor_1"
        ]
        self.assertAlmostEqual(metadata["scaler_mean"][-1], training_values.mean())
        self.assertEqual(arrays["x_test"].shape, (2, 2, 4))
        np.testing.assert_allclose(arrays["y_test"], [150, 5])
        self.assertEqual(arrays["x_validation"].shape, (5, 2, 4))
        self.assertEqual(arrays["y_validation"].tolist(), [1.0] * 5)
        self.assertEqual(
            arrays["validation_engine_ids"].tolist(),
            [metadata["validation_engine_ids"][0]] * 5,
        )
        first_training_engine = min(metadata["training_engine_ids"])
        first_sensor_value = train.loc[
            (train["unit_id"] == first_training_engine) & (train["cycle"] == 1),
            "sensor_1",
        ].iloc[0]
        expected_scaled_value = (
            first_sensor_value - metadata["scaler_mean"][-1]
        ) / metadata["scaler_scale"][-1]
        self.assertAlmostEqual(
            float(arrays["x_train"][0, 0, -1]), expected_scaled_value, places=6
        )


if __name__ == "__main__":
    unittest.main()
