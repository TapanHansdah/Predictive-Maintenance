"""Compare C++ ONNX predictions with ONNX Runtime predictions in Python."""

import argparse
import csv
from pathlib import Path

import numpy as np


def verify_predictions(
    model_path: Path,
    arrays_path: Path,
    predictions_path: Path,
    absolute_tolerance: float = 1e-4,
    relative_tolerance: float = 1e-4,
) -> dict[str, float]:
    """Verify C++ predictions match ONNX Runtime on the identical test windows."""
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "Install the optional inference dependency with "
            "`python -m pip install -e \".[inference]\"`"
        ) from error

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Preprocessed arrays not found: {arrays_path}")
    if not predictions_path.is_file():
        raise FileNotFoundError(f"C++ predictions not found: {predictions_path}")

    with np.load(arrays_path, allow_pickle=False) as arrays:
        test_windows = arrays["x_test"].copy()
        expected_engine_ids = arrays["test_engine_ids"].astype(np.int64)
    if test_windows.ndim != 3 or len(test_windows) != len(expected_engine_ids):
        raise ValueError("Test windows and engine IDs have incompatible shapes")

    with predictions_path.open(newline="", encoding="utf-8") as predictions_file:
        reader = csv.DictReader(predictions_file)
        if reader.fieldnames != ["engine_id", "predicted_rul"]:
            raise ValueError(
                "Prediction CSV must have engine_id,predicted_rul columns"
            )
        rows = list(reader)
    actual_engine_ids = np.asarray(
        [int(row["engine_id"]) for row in rows], dtype=np.int64
    )
    cpp_predictions = np.asarray(
        [float(row["predicted_rul"]) for row in rows], dtype=np.float32
    )
    if not np.array_equal(actual_engine_ids, expected_engine_ids):
        raise ValueError("C++ prediction engine IDs/order do not match test arrays")
    if len(cpp_predictions) != len(test_windows):
        raise ValueError("C++ prediction count does not match test engine count")
    if not np.isfinite(cpp_predictions).all():
        raise ValueError("C++ predictions contain non-finite values")

    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    python_predictions = np.asarray(
        [
            session.run(
                [output_name],
                {input_name: window[np.newaxis, ...].astype(np.float32)},
            )[0].reshape(-1)[0]
            for window in test_windows
        ],
        dtype=np.float32,
    )
    differences = np.abs(cpp_predictions - python_predictions)
    if not np.allclose(
        cpp_predictions,
        python_predictions,
        atol=absolute_tolerance,
        rtol=relative_tolerance,
    ):
        worst_engine_id = int(expected_engine_ids[np.argmax(differences)])
        raise AssertionError(
            f"C++/Python ONNX predictions differ: max_abs_error="
            f"{float(differences.max()):.8g} at engine {worst_engine_id}"
        )

    return {
        "engines_compared": float(len(test_windows)),
        "max_absolute_error": float(differences.max(initial=0.0)),
        "mean_absolute_error": float(differences.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--absolute-tolerance", type=float, default=1e-4)
    parser.add_argument("--relative-tolerance", type=float, default=1e-4)
    arguments = parser.parse_args()
    if arguments.absolute_tolerance < 0 or arguments.relative_tolerance < 0:
        parser.error("Tolerances must be non-negative")

    result = verify_predictions(
        arguments.model,
        arguments.arrays,
        arguments.predictions,
        arguments.absolute_tolerance,
        arguments.relative_tolerance,
    )
    print(
        f"Parity passed for {int(result['engines_compared'])} engines; "
        f"max abs error={result['max_absolute_error']:.8g}, "
        f"mean abs error={result['mean_absolute_error']:.8g}"
    )


if __name__ == "__main__":
    main()
