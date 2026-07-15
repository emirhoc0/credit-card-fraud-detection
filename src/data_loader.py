"""Loading and schema validation for the raw creditcard.csv dataset."""

from pathlib import Path

import pandas as pd

from src.config import KAGGLE_DATASET_URL, RAW_DATA_PATH, TARGET_COL

EXPECTED_COLUMNS = (
    ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", TARGET_COL]
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when data/raw/creditcard.csv is missing."""

    def __init__(self, path: Path):
        message = (
            f"Could not find the dataset at '{path}'.\n\n"
            "Download the Kaggle 'Credit Card Fraud Detection' dataset from:\n"
            f"  {KAGGLE_DATASET_URL}\n"
            f"and place the extracted 'creditcard.csv' at:\n"
            f"  {path}"
        )
        super().__init__(message)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset and validate its schema.

    Raises:
        DatasetNotFoundError: if the CSV is not present at `path`.
        ValueError: if the CSV is present but missing expected columns.
    """
    if not path.exists():
        raise DatasetNotFoundError(path)

    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if any expected column (Time, V1-V28, Amount, Class) is missing."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}. "
            "Make sure this is the standard Kaggle creditcard.csv file."
        )
