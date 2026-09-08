"""Dataset loading and structural validation for C-MAPSS."""

from pathlib import Path

import pandas as pd
import numpy as np

IDENTIFIER_COLUMNS = ["unit_id", "cycle"]
SETTING_COLUMNS = [f"setting_{index}" for index in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{index}" for index in range(1, 22)]
FEATURE_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS
CMAPSS_COLUMNS = IDENTIFIER_COLUMNS + FEATURE_COLUMNS


def read_cmapss_file(path: Path) -> pd.DataFrame:
    """Read one C-MAPSS trajectory file and validate its 26-column layout."""
    if not path.is_file():
        raise FileNotFoundError(f"Required C-MAPSS file not found: {path}")

    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if frame.empty:
        raise ValueError(f"C-MAPSS file is empty: {path}")
    if frame.shape[1] != len(CMAPSS_COLUMNS):
        raise ValueError(
            f"Expected {len(CMAPSS_COLUMNS)} columns in {path}, "
            f"found {frame.shape[1]}"
        )

    frame.columns = CMAPSS_COLUMNS
    if frame.isna().any().any():
        raise ValueError(f"Missing values found in C-MAPSS file: {path}")
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Non-finite values found in C-MAPSS file: {path}")
    if (frame["unit_id"] < 1).any() or (frame["cycle"] < 1).any():
        raise ValueError(f"Engine IDs and cycles must be positive in {path}")
    if not (frame[IDENTIFIER_COLUMNS] % 1 == 0).all().all():
        raise ValueError(f"Engine IDs and cycles must be integers in {path}")
    if frame.duplicated(IDENTIFIER_COLUMNS).any():
        raise ValueError(f"Duplicate engine-cycle rows found in {path}")

    return frame


def load_fd001(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load and validate the FD001 train, test, and test-RUL files."""
    train = read_cmapss_file(data_dir / "train_FD001.txt")
    test = read_cmapss_file(data_dir / "test_FD001.txt")

    rul_path = data_dir / "RUL_FD001.txt"
    if not rul_path.is_file():
        raise FileNotFoundError(f"Required C-MAPSS file not found: {rul_path}")
    rul_frame = pd.read_csv(rul_path, sep=r"\s+", header=None, engine="python")
    if rul_frame.shape[1] != 1:
        raise ValueError(f"Expected one RUL value per row in {rul_path}")
    test_rul = rul_frame.iloc[:, 0]
    if (
        test_rul.empty
        or test_rul.isna().any()
        or not np.isfinite(test_rul.to_numpy(dtype=np.float64)).all()
        or (test_rul < 0).any()
        or not (test_rul % 1 == 0).all()
    ):
        raise ValueError(f"Invalid test RUL values in {rul_path}")

    train_ids = set(train["unit_id"].unique())
    test_ids = sorted(test["unit_id"].unique())
    if train_ids != set(range(1, len(train_ids) + 1)):
        raise ValueError("Training engine IDs must be consecutive starting at 1")
    if test_ids != list(range(1, len(test_ids) + 1)):
        raise ValueError("Test engine IDs must be consecutive starting at 1")
    if len(test_rul) != len(test_ids):
        raise ValueError(
            f"Found {len(test_ids)} test engines but {len(test_rul)} RUL labels"
        )

    return train, test, test_rul.reset_index(drop=True).astype("int64")
