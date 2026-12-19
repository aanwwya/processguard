"""Tests for the deterministic process simulator."""

from __future__ import annotations

import pandas as pd
import pytest

from app.simulator.generate import generate_dataset
from app.simulator.spec import FAULTS, NORMAL_FAULT_ID, SENSOR_NAMES


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return generate_dataset(seed=7, runs_per_scenario=5, samples_per_run=120, onset=40)


def test_deterministic_output(dataset: pd.DataFrame) -> None:
    again = generate_dataset(seed=7, runs_per_scenario=5, samples_per_run=120, onset=40)
    pd.testing.assert_frame_equal(dataset, again)


def test_schema_and_no_missing_values(dataset: pd.DataFrame) -> None:
    for column in ("run_id", "sample", "fault_id", "fault_type", "split", "operating_mode"):
        assert column in dataset.columns
    for sensor in SENSOR_NAMES:
        assert sensor in dataset.columns
    assert dataset[SENSOR_NAMES].isna().sum().sum() == 0


def test_all_scenarios_present(dataset: pd.DataFrame) -> None:
    expected = {NORMAL_FAULT_ID} | {fault.id for fault in FAULTS}
    assert set(dataset["fault_id"].unique()) == expected


def test_split_is_assigned_per_run(dataset: pd.DataFrame) -> None:
    splits_per_run = dataset.groupby("run_id")["split"].nunique()
    assert (splits_per_run == 1).all()
    splits = dataset.groupby("run_id")["split"].first()
    assert set(splits.unique()) == {"train", "val", "test"}
    assert (dataset.groupby("run_id")["operating_mode"].nunique() == 1).all()


def test_cause_sensors_recorded(dataset: pd.DataFrame) -> None:
    normal = dataset[dataset["fault_id"] == NORMAL_FAULT_ID]
    assert (normal["cause_sensors"] == "").all()
    faulty = dataset[dataset["fault_id"] != NORMAL_FAULT_ID]
    assert (faulty["cause_sensors"] != "").all()


def test_faults_change_sensor_behaviour(dataset: pd.DataFrame) -> None:
    """Faults should measurably shift at least one sensor after onset."""
    normal = dataset[(dataset["fault_id"] == 0) & (dataset["time_offset"] >= 0)]
    dirty = dataset[(dataset["fault_id"] == 3) & (dataset["time_offset"] >= 0)]
    normal_mean = normal["reactor_temp"].mean()
    dirty_mean = dirty["reactor_temp"].mean()
    assert abs(normal_mean - dirty_mean) > 0.5
