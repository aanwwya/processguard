"""Tests for the preprocessing pipeline (leakage, scaling, windows)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.preprocessing import (
    build_windows,
    fit_scaler,
    transform_features,
    window_feature_matrix,
)


def _toy_frame(val_scale: float = 1.0) -> pd.DataFrame:
    """Three runs (train normal, val faulty, test faulty) with two sensors."""
    rows: list[dict[str, object]] = []
    configs = [
        (1, "train", 0, 1.0),
        (2, "val", 1, val_scale),
        (3, "test", 1, val_scale),
    ]
    for run_id, split, fault_id, scale in configs:
        for sample in range(50):
            rows.append(
                {
                    "run_id": run_id,
                    "sample": sample,
                    "fault_id": fault_id,
                    "fault_type": "toy",
                    "fault_family": "toy",
                    "operating_mode": "nominal",
                    "split": split,
                    "time_offset": sample - 20,
                    "cause_sensors": "a",
                    "a": float(sample) * scale,
                    "b": float(run_id * 100 + sample) * scale,
                }
            )
    return pd.DataFrame(rows)


def test_scaler_is_fit_on_train_normal_only() -> None:
    base = _toy_frame(val_scale=1.0)
    perturbed = _toy_frame(val_scale=1000.0)
    base_state = fit_scaler(base)
    perturbed_state = fit_scaler(perturbed)

    assert base_state.features == ["a", "b"]
    assert base_state.mean == perturbed_state.mean
    assert base_state.scale == perturbed_state.scale
    assert base_state.mean[0] == pytest.approx(24.5)


def test_transformed_training_normal_has_zero_mean() -> None:
    frame = _toy_frame()
    state = fit_scaler(frame)
    train = frame[(frame["split"] == "train") & (frame["fault_id"] == 0)]
    transformed = transform_features(train, state)
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(transformed.std(axis=0), 1.0, atol=1e-9)


def test_windows_never_cross_runs() -> None:
    frame = _toy_frame()
    state = fit_scaler(frame)
    windows, meta = build_windows(frame, state, window_size=10, stride=5)

    assert windows.shape == (27, 10, 2)
    assert len(meta) == 27
    assert (meta["window_end"] - meta["window_start"] == 9).all()

    # Within run 1 sensor "a" is strictly increasing, so each window is monotonic.
    first_run = windows[meta["run_id"].to_numpy() == 1]
    assert np.all(np.diff(first_run[:, :, 0], axis=1) > 0)


def test_window_feature_matrix_shape() -> None:
    frame = _toy_frame()
    state = fit_scaler(frame)
    windows, _ = build_windows(frame, state, window_size=10, stride=5)
    matrix, names = window_feature_matrix(windows, state.features)
    assert matrix.shape == (27, 10)
    assert names[:2] == ["a__mean", "b__mean"]
    assert names[-1] == "b__last"
