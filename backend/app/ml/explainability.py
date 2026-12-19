"""Explainability: sensor deviations, SHAP attribution, and correlation analysis.

Attribution results are diagnostic leads, not proof of physical causation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.services.preprocessing import ScalerState, feature_sensor_name


def sensor_deviations(raw_sample: np.ndarray, scaler: ScalerState) -> list[dict[str, Any]]:
    """Rank sensors by absolute z-score relative to the normal baseline."""
    values = np.asarray(raw_sample, dtype=np.float64)
    mean = np.asarray(scaler.mean, dtype=np.float64)
    scale = np.asarray(scaler.scale, dtype=np.float64)
    z_scores = (values - mean) / scale
    order = np.argsort(-np.abs(z_scores))
    return [
        {
            "sensor": scaler.features[index],
            "value": float(values[index]),
            "baseline": float(mean[index]),
            "z_score": float(z_scores[index]),
            "abs_z": float(abs(z_scores[index])),
        }
        for index in order
    ]


def rank_sensors_from_feature_contributions(
    feature_contributions: np.ndarray,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Sum absolute feature contributions per sensor and return a ranked list."""
    totals: dict[str, float] = {}
    for name, value in zip(feature_names, feature_contributions, strict=True):
        sensor = feature_sensor_name(name)
        totals[sensor] = totals.get(sensor, 0.0) + float(abs(value))
    return sorted(totals.items(), key=lambda item: item[1], reverse=True)


def make_tree_explainer(model: Any) -> Any:
    """Create a SHAP TreeExplainer for a fitted tree model."""
    import shap

    return shap.TreeExplainer(model)


def shap_values_for_classifier(
    classifier: Any,
    X: np.ndarray,
    explainer: Any | None = None,
) -> np.ndarray:
    """Return SHAP values of shape ``(n_samples, n_features)`` for the predicted class."""
    data = np.asarray(X)
    if explainer is None:
        explainer = make_tree_explainer(classifier.model)
    raw_values = explainer.shap_values(data)
    probabilities = classifier.predict_proba(data)
    predicted_index = probabilities.argmax(axis=1)
    n_samples = len(data)
    n_features = data.shape[1]

    if isinstance(raw_values, list):
        stacked = np.stack([np.asarray(block) for block in raw_values], axis=-1)
    else:
        stacked = np.asarray(raw_values)

    if stacked.ndim == 2:
        selected = stacked
    elif stacked.ndim == 3:
        if stacked.shape[0] == n_samples:
            selected = stacked[np.arange(n_samples), :, predicted_index]
        elif stacked.shape[1] == n_samples:
            stacked = np.transpose(stacked, (1, 2, 0))
            selected = stacked[np.arange(n_samples), :, predicted_index]
        else:
            selected = stacked.reshape(n_samples, n_features, -1)[
                np.arange(n_samples), :, predicted_index
            ]
    else:
        selected = stacked.reshape(n_samples, n_features, -1)[
            np.arange(n_samples), :, predicted_index
        ]
    return selected.astype(np.float64)


def compute_correlation_matrix(sensor_data: np.ndarray) -> np.ndarray:
    """Return the sensor-by-sensor Pearson correlation matrix."""
    return np.corrcoef(np.asarray(sensor_data, dtype=np.float64), rowvar=False)


def correlated_sensor_changes(
    correlation_matrix: np.ndarray,
    feature_names: list[str],
    deviations: list[dict[str, Any]],
    *,
    threshold: float = 0.5,
    top_deviating: int = 5,
    max_pairs: int = 10,
) -> list[dict[str, Any]]:
    """Find sensors that co-vary with the top deviating sensors."""
    index_by_sensor = {name: i for i, name in enumerate(feature_names)}
    z_by_sensor = {item["sensor"]: item["z_score"] for item in deviations}
    leaders = [item["sensor"] for item in deviations[:top_deviating]]

    pairs: list[dict[str, Any]] = []
    for leader in leaders:
        leader_index = index_by_sensor.get(leader)
        if leader_index is None:
            continue
        for sensor, index in index_by_sensor.items():
            if sensor == leader:
                continue
            correlation = float(correlation_matrix[leader_index, index])
            if abs(correlation) >= threshold:
                pairs.append(
                    {
                        "sensor": sensor,
                        "correlated_with": leader,
                        "correlation": correlation,
                        "z_score": float(z_by_sensor.get(sensor, 0.0)),
                    }
                )
    pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)
    return pairs[:max_pairs]
