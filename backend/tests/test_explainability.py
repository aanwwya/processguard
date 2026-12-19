"""Tests for explainability and attribution evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.evaluation import rca_metrics, sweep_thresholds
from app.ml.explainability import rank_sensors_from_feature_contributions, sensor_deviations
from app.services.preprocessing import ScalerState


def test_sensor_deviations_rank_by_magnitude() -> None:
    scaler = ScalerState(features=["a", "b", "c"], mean=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
    deviations = sensor_deviations(np.array([1.0, -4.0, 2.0]), scaler)
    assert [item["sensor"] for item in deviations] == ["b", "c", "a"]
    assert deviations[0]["z_score"] == -4.0


def test_rank_sensors_aggregates_feature_statistics() -> None:
    names = ["a__mean", "a__std", "b__mean"]
    ranked = rank_sensors_from_feature_contributions(np.array([1.0, 1.0, 5.0]), names)
    assert ranked[0][0] == "b"
    assert ranked[1][0] == "a"
    assert ranked[1][1] == 2.0


def test_rca_metrics_known_ranking() -> None:
    rankings = [["a", "b", "c"], ["b", "a", "c"]]
    causes = [["a"], ["c"]]
    result = rca_metrics(rankings, causes)
    assert result["top_k_hit_rate"]["1"] == 0.5
    assert result["top_k_hit_rate"]["3"] == 1.0
    assert result["mrr"] == pytest.approx(2.0 / 3.0)


def test_sweep_thresholds_behaviour() -> None:
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])
    y_true = np.array([0] * 100 + [1] * 100)
    rows = sweep_thresholds(scores, y_true, quantiles=(0.9, 0.99))
    assert len(rows) == 2
    assert all(0.0 <= row["false_positive_rate"] <= 1.0 for row in rows)
