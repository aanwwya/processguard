"""Dataset loading, validation, and summary helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.config import settings
from app.simulator.spec import SENSOR_NAMES

REQUIRED_META_COLUMNS: tuple[str, ...] = (
    "run_id",
    "sample",
    "fault_id",
    "fault_type",
    "fault_family",
    "operating_mode",
    "split",
    "time_offset",
    "cause_sensors",
)
META_COLUMNS: set[str] = set(REQUIRED_META_COLUMNS)


class DatasetError(ValueError):
    """Raised when a dataset does not match the expected schema."""


def sensor_columns(df: pd.DataFrame) -> list[str]:
    """Return the sensor columns (everything that is not metadata)."""
    return [column for column in df.columns if column not in META_COLUMNS]


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate the simulator/processed dataset schema and sensor values."""
    missing = [column for column in REQUIRED_META_COLUMNS if column not in df.columns]
    if missing:
        raise DatasetError(f"Dataset is missing required columns: {', '.join(missing)}")

    features = sensor_columns(df)
    if not features:
        raise DatasetError("Dataset has no sensor columns")
    if len(df) == 0:
        raise DatasetError("Dataset is empty")

    non_numeric = [column for column in features if not pd.api.types.is_numeric_dtype(df[column])]
    if non_numeric:
        raise DatasetError(f"Sensor columns must be numeric: {', '.join(non_numeric)}")

    missing_values = df[features].isna().sum()
    if int(missing_values.sum()) > 0:
        bad = missing_values[missing_values > 0].index.tolist()
        raise DatasetError(f"Sensor columns contain missing values: {', '.join(bad)}")


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the processed dataset from disk and validate it."""
    dataset_path = path or settings.dataset_path
    if not Path(dataset_path).exists():
        raise DatasetError(
            f"Dataset not found at {dataset_path}. Run `python -m scripts.bootstrap` first."
        )
    df = pd.read_parquet(dataset_path)
    validate_dataset(df)
    return df


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return descriptive statistics used by the dashboard and explorer."""
    features = sensor_columns(df)
    return {
        "rows": int(len(df)),
        "runs": int(df["run_id"].nunique()),
        "sensors": len(features),
        "faults": int(df.loc[df["fault_id"] != 0, "fault_id"].nunique()),
        "missing_values": int(df[features].isna().sum().sum()),
        "constant_features": constant_features(df, features),
        "split_runs": df.groupby("split")["run_id"].nunique().to_dict(),
        "mode_counts": df["operating_mode"].value_counts().to_dict(),
        "fault_counts": df["fault_type"].value_counts().to_dict(),
        "sensor_stats": {
            name: {
                "mean": float(df[name].mean()),
                "std": float(df[name].std()),
                "min": float(df[name].min()),
                "max": float(df[name].max()),
            }
            for name in features
        },
    }


def constant_features(df: pd.DataFrame, features: list[str] | None = None) -> list[str]:
    """Return sensor columns that are constant (zero variance)."""
    columns = features if features is not None else sensor_columns(df)
    return [column for column in columns if float(df[column].std()) == 0.0]


def resolve_sensor_columns() -> list[str]:
    """Return the sensor columns defined by the simulator specification."""
    return list(SENSOR_NAMES)
