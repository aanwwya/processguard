"""Reusable preprocessing pipeline.

Fits a standard scaler on the normal training split, persists the fitted state,
builds sliding windows within runs, and turns windows into feature vectors for
classification.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.data_loader import constant_features, sensor_columns

WINDOW_STATS: tuple[str, ...] = ("mean", "std", "min", "max", "last")


@dataclass
class ScalerState:
    """Fitted feature scaler and the feature list it applies to."""

    features: list[str]
    mean: list[float]
    scale: list[float]


def fit_scaler(
    train_df: pd.DataFrame,
    features: list[str] | None = None,
    *,
    normal_only: bool = True,
) -> ScalerState:
    """Fit a standard scaler on the training split.

    With ``normal_only`` (the default) only normal operating rows from the training
    split are used, so scaling reflects the healthy baseline and never sees
    validation/test data.
    """
    train_rows = train_df[train_df["split"] == "train"]
    if normal_only:
        train_rows = train_rows[train_rows["fault_id"] == 0]
    if len(train_rows) == 0:
        raise ValueError("No training rows available to fit the scaler")

    chosen = features if features is not None else sensor_columns(train_df)
    usable = [column for column in chosen if column not in constant_features(train_rows, chosen)]
    values = train_rows[usable].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return ScalerState(features=usable, mean=mean.tolist(), scale=std.tolist())


def transform_features(df: pd.DataFrame, state: ScalerState) -> np.ndarray:
    """Scale a dataframe's sensor columns using a fitted ``ScalerState``."""
    values = df[state.features].to_numpy(dtype=np.float64)
    mean = np.asarray(state.mean, dtype=np.float64)
    scale = np.asarray(state.scale, dtype=np.float64)
    return (values - mean) / scale


def save_config(
    path: Path,
    state: ScalerState,
    *,
    window_size: int,
    stride: int,
    onset: int,
) -> None:
    """Write the preprocessing configuration (including scaler) to JSON."""
    payload: dict[str, Any] = {
        "scaler": asdict(state),
        "window_size": window_size,
        "stride": stride,
        "onset": onset,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_config(path: Path) -> dict[str, Any]:
    """Read a persisted preprocessing configuration."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "scaler": ScalerState(**raw["scaler"]),
        "window_size": int(raw["window_size"]),
        "stride": int(raw["stride"]),
        "onset": int(raw["onset"]),
    }


def build_windows(
    df: pd.DataFrame,
    state: ScalerState,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build sliding windows within each run.

    Returns ``(windows, meta)`` where ``windows`` has shape
    ``(n_windows, window_size, n_features)`` and ``meta`` has one row per window.
    Windows never cross run boundaries.
    """
    windows: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for run_id, run_df in df.groupby("run_id", sort=True):
        run_df = run_df.sort_values("sample")
        values = transform_features(run_df, state)
        n_rows = len(values)
        if n_rows < window_size:
            continue
        first = run_df.iloc[0]
        samples = run_df["sample"].to_numpy()
        offsets = run_df["time_offset"].to_numpy()
        for start in range(0, n_rows - window_size + 1, stride):
            end = start + window_size
            windows.append(values[start:end])
            meta_rows.append(
                {
                    "run_id": int(run_id),
                    "window_start": int(samples[start]),
                    "window_end": int(samples[end - 1]),
                    "min_time_offset": int(offsets[start]),
                    "max_time_offset": int(offsets[end - 1]),
                    "fault_id": int(first["fault_id"]),
                    "fault_type": first["fault_type"],
                    "operating_mode": first["operating_mode"],
                    "split": first["split"],
                    "cause_sensors": first["cause_sensors"],
                }
            )

    n_features = len(state.features)
    if windows:
        window_array = np.stack(windows).astype(np.float32)
    else:
        window_array = np.empty((0, window_size, n_features), dtype=np.float32)
    return window_array, pd.DataFrame(meta_rows)


def window_feature_matrix(windows: np.ndarray, features: list[str]) -> tuple[np.ndarray, list[str]]:
    """Turn raw windows into a tabular feature matrix (mean/std/min/max/last)."""
    stats = [
        windows.mean(axis=1),
        windows.std(axis=1),
        windows.min(axis=1),
        windows.max(axis=1),
        windows[:, -1, :],
    ]
    matrix = np.concatenate(stats, axis=1)
    names = [f"{feature}__{stat}" for stat in WINDOW_STATS for feature in features]
    return matrix.astype(np.float32), names


def feature_sensor_name(feature_name: str) -> str:
    """Return the sensor name encoded in a window feature name."""
    return feature_name.split("__")[0]


def feature_stat(feature_name: str) -> str:
    """Return the statistic (mean/std/min/max/last) of a window feature name."""
    return feature_name.split("__")[1]
