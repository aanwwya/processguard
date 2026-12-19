"""Fault diagnosis service: classify a window and explain contributing sensors."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import DatasetRecord, Experiment
from app.ml.explainability import (
    compute_correlation_matrix,
    correlated_sensor_changes,
    rank_sensors_from_feature_contributions,
    sensor_deviations,
    shap_values_for_classifier,
)
from app.services import dataset_service, model_service
from app.services.preprocessing import (
    transform_features,
    window_feature_matrix,
)
from app.simulator.spec import fault_name

_CORRELATION_CACHE: dict[str, np.ndarray] = {}


def _normal_correlation(df: pd.DataFrame, features: list[str], cache_key: str) -> np.ndarray:
    if cache_key in _CORRELATION_CACHE:
        return _CORRELATION_CACHE[cache_key]
    if {"split", "fault_id"}.issubset(df.columns):
        normal = df[(df["split"] == "train") & (df["fault_id"] == 0)]
    else:
        normal = df
    if normal.empty:
        normal = df
    matrix = np.nan_to_num(compute_correlation_matrix(normal[features].to_numpy()))
    _CORRELATION_CACHE[cache_key] = matrix
    return matrix


def _resolve_dataset(session: Session, dataset_id: int | None) -> DatasetRecord:
    if dataset_id is not None:
        record = dataset_service.get_dataset_record(session, dataset_id)
        if record is None:
            raise LookupError(f"Dataset {dataset_id} not found")
        return record
    records = list(
        session.scalars(
            select(DatasetRecord).where(DatasetRecord.source == "simulator").limit(1)
        )
    )
    if not records:
        raise LookupError("No simulator dataset available; run bootstrap first")
    return records[0]


def _select_window(
    df: pd.DataFrame,
    simulation_run: int | None,
    window_start: int | None,
    window_size: int,
    onset: int,
) -> tuple[int, int, pd.DataFrame]:
    """Select the simulation run and window to diagnose."""
    has_labels = {"split", "fault_id"}.issubset(df.columns)
    if simulation_run is None:
        source = df[(df["split"] == "test") & (df["fault_id"] != 0)] if has_labels else df
        if source.empty:
            source = df
        selected_run = int(source["run_id"].iloc[0])
    else:
        selected_run = int(simulation_run)

    run_df = df[df["run_id"] == selected_run].sort_values("sample")
    if run_df.empty:
        raise LookupError(f"Run {selected_run} not found")
    if len(run_df) < window_size:
        raise ValueError("Selected run is shorter than the window size")

    minimum = int(run_df["sample"].min())
    maximum = int(run_df["sample"].max()) - window_size + 1
    requested = int(window_start) if window_start is not None else minimum + onset
    start = max(minimum, min(requested, maximum))
    window_rows = run_df[(run_df["sample"] >= start) & (run_df["sample"] < start + window_size)]
    return selected_run, start, window_rows


def run_diagnosis(
    session: Session,
    *,
    model_id: str = "xgboost",
    dataset_id: int | None = None,
    simulation_run: int | None = None,
    window_start: int | None = None,
) -> Experiment:
    """Diagnose a window and persist the classification + explanation."""
    started = time.perf_counter()
    record = _resolve_dataset(session, dataset_id)
    df = dataset_service.load_record_dataframe(record)
    preprocessing = model_service.get_preprocessing()
    window_size: int = preprocessing["window_size"]
    onset: int = preprocessing["onset"]
    scaler = model_service.get_scaler()

    selected_run, start, window_rows = _select_window(
        df, simulation_run, window_start, window_size, onset
    )
    scaled_window = transform_features(window_rows, scaler)
    window_tensor = scaled_window.reshape(1, window_size, len(scaler.features))
    X_window, feature_names = window_feature_matrix(window_tensor, scaler.features)

    classifier = model_service.get_classifier(model_id)
    probabilities_row = classifier.predict_proba(X_window)[0]
    classes = classifier.classes
    best_index = int(np.argmax(probabilities_row))
    best_probability = float(probabilities_row[best_index])
    is_unknown = best_probability < classifier.unknown_threshold
    predicted_id = -1 if is_unknown else int(classes[best_index])

    explainer = model_service.get_explainer(model_id)
    shap_row = shap_values_for_classifier(classifier, X_window, explainer)[0]
    ranked = rank_sensors_from_feature_contributions(shap_row, feature_names)
    total_contribution = sum(value for _, value in ranked) or 1.0
    top_contributors = [
        {
            "sensor": sensor,
            "contribution": float(value),
            "share": float(value / total_contribution),
        }
        for sensor, value in ranked[:10]
    ]

    raw_last = window_rows[scaler.features].iloc[-1].to_numpy(dtype=np.float64)
    deviations = sensor_deviations(raw_last, scaler)[:12]
    correlation = _normal_correlation(df, scaler.features, cache_key=str(record.path))
    correlated = correlated_sensor_changes(correlation, scaler.features, deviations)

    class_probabilities: list[dict[str, Any]] = [
        {
            "fault_id": int(class_id),
            "fault_name": fault_name(int(class_id)),
            "probability": float(probability),
        }
        for class_id, probability in zip(classes, probabilities_row, strict=True)
    ]
    class_probabilities.sort(key=lambda item: item["probability"], reverse=True)

    last_row = window_rows.iloc[-1]
    cause_text = str(last_row.get("cause_sensors", ""))
    ground_truth = {
        "fault_id": int(last_row.get("fault_id", 0)),
        "fault_type": str(last_row.get("fault_type", "normal")),
        "cause_sensors": [name for name in cause_text.split(";") if name],
        "operating_mode": str(last_row.get("operating_mode", "unknown")),
    }

    registry_models = model_service.get_registry().get("models", {})
    model_name = str(registry_models.get(model_id, {}).get("name", model_id))
    result: dict[str, Any] = {
        "model_id": model_id,
        "model_name": model_name,
        "prediction": {
            "fault_id": predicted_id,
            "fault_name": "unknown" if is_unknown else fault_name(predicted_id),
            "confidence": best_probability,
            "uncertain": is_unknown,
            "unknown_threshold": classifier.unknown_threshold,
        },
        "class_probabilities": class_probabilities,
        "top_contributors": top_contributors,
        "deviations": deviations,
        "correlated_changes": correlated,
        "window": {
            "simulation_run": selected_run,
            "window_start": start,
            "window_end": start + window_size - 1,
            "window_size": window_size,
        },
        "ground_truth": ground_truth,
        "explanation_method": "SHAP TreeExplainer, aggregated per sensor across window statistics",
        "caution": "Contributions are diagnostic leads, not proof of physical causation.",
    }
    elapsed = time.perf_counter() - started

    experiment = Experiment(
        name=f"{model_id} diagnosis of run {selected_run}",
        kind="diagnosis",
        dataset_id=record.id,
        model_id=model_id,
        config={
            "model_id": model_id,
            "model_version": str(registry_models.get(model_id, {}).get("version", "1")),
            "dataset_id": record.id,
            "simulation_run": selected_run,
            "window_start": start,
            "window_size": window_size,
            "unknown_probability_threshold": float(classifier.unknown_threshold),
        },
        summary=result,
        metrics={},
        execution_seconds=elapsed,
    )
    session.add(experiment)
    session.commit()
    session.refresh(experiment)
    return experiment


def get_diagnosis(session: Session, run_id: int) -> Experiment | None:
    """Return a diagnosis experiment or ``None``."""
    experiment = session.get(Experiment, run_id)
    if experiment is None or experiment.kind != "diagnosis":
        return None
    return experiment


def explanation_payload(experiment: Experiment) -> dict[str, Any]:
    """Return the explanation portion of a stored diagnosis."""
    summary = experiment.summary or {}
    return {
        "run_id": experiment.id,
        "model_id": experiment.model_id,
        "prediction": summary.get("prediction"),
        "top_contributors": summary.get("top_contributors", []),
        "deviations": summary.get("deviations", []),
        "correlated_changes": summary.get("correlated_changes", []),
        "window": summary.get("window"),
        "ground_truth": summary.get("ground_truth"),
        "explanation_method": summary.get("explanation_method"),
        "caution": summary.get("caution"),
    }
