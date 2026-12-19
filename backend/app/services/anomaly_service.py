"""Anomaly detection service: scoring datasets and recording detection runs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import DatasetRecord, Experiment
from app.ml.evaluation import binary_metrics, per_fault_detection_rate
from app.services import dataset_service, model_service
from app.services.preprocessing import transform_features
from app.simulator.spec import (
    FAULTS,
    NORMAL_FAULT_ID,
    NORMAL_FAULT_NAME,
    fault_family,
    fault_name,
)

SCORE_POINT_LIMIT = 2000
THRESHOLD_SWEEP_QUANTILE_RANGE = (0.80, 0.999)


@dataclass
class DetectionResult:
    """Per-sample detection output for a dataset."""

    scores: np.ndarray
    flags: np.ndarray
    t2: np.ndarray | None = None
    spe: np.ndarray | None = None


def fault_name_map() -> dict[int, str]:
    """Return a mapping of fault id to human-readable name."""
    names = {NORMAL_FAULT_ID: NORMAL_FAULT_NAME}
    names.update({fault.id: fault.name for fault in FAULTS})
    return names


def score_dataframe(df: pd.DataFrame, model_id: str) -> DetectionResult:
    """Score every row of ``df`` with the requested anomaly model."""
    scaler = model_service.get_scaler()
    features = transform_features(df, scaler)
    if model_id == "pca":
        pca = model_service.get_pca()
        t2, spe = pca.score(features)
        t2_threshold = max(float(pca.t2_threshold), 1e-12)
        spe_threshold = max(float(pca.spe_threshold), 1e-12)
        flags = (t2 > t2_threshold) | (spe > spe_threshold)
        scores = np.maximum(t2 / t2_threshold, spe / spe_threshold)
        return DetectionResult(scores=scores, flags=flags, t2=t2, spe=spe)
    if model_id == "isolation_forest":
        forest = model_service.get_isolation_forest()
        scores = forest.score(features)
        flags = scores > float(forest.threshold)
        return DetectionResult(scores=scores, flags=flags)
    raise ValueError(f"Unsupported detection model: {model_id}")


def _optional_list(values: np.ndarray | None, length: int) -> list[float | None]:
    if values is None:
        return [None] * length
    return [float(value) for value in values]


def _has_labels(df: pd.DataFrame) -> bool:
    return {"fault_id", "split", "time_offset"}.issubset(df.columns)


def summarize_detection(
    df: pd.DataFrame,
    model_id: str,
    result: DetectionResult,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the summary and (when labels exist) evaluation metrics."""
    total = int(len(df))
    flagged = int(np.sum(result.flags))
    summary: dict[str, Any] = {
        "model_id": model_id,
        "total_samples": total,
        "anomalies": flagged,
        "normal": total - flagged,
        "anomaly_rate": flagged / total if total else 0.0,
    }
    metrics: dict[str, Any] = {}
    if _has_labels(df) and bool((df["split"] == "test").any()):
        in_scope = (
            (df["split"] == "test") & ((df["fault_id"] == 0) | (df["time_offset"] >= 0))
        ).to_numpy()
        if bool(in_scope.any()) and bool((df.loc[in_scope, "fault_id"] != 0).any()):
            y_true = (df.loc[in_scope, "fault_id"].to_numpy() != 0).astype(int)
            y_pred = result.flags[in_scope].astype(int)
            metrics["point"] = binary_metrics(y_true, y_pred, result.scores[in_scope])
            faulty = in_scope & (df["fault_id"].to_numpy() != 0)
            metrics["per_fault_detection_rate"] = per_fault_detection_rate(
                df.loc[faulty, "fault_id"].to_numpy(),
                result.flags[faulty],
                fault_name_map(),
            )
    return summary, metrics


def _detection_thresholds(model_id: str) -> dict[str, float]:
    """Return the configured alarm threshold(s) for a detection model."""
    if model_id == "pca":
        pca = model_service.get_pca()
        return {"score": 1.0, "t2": float(pca.t2_threshold), "spe": float(pca.spe_threshold)}
    forest = model_service.get_isolation_forest()
    return {"score": float(forest.threshold)}


def _detection_config(model_id: str, dataset_id: int) -> dict[str, Any]:
    preprocessing = model_service.get_preprocessing()
    registry_model = model_service.get_registry().get("models", {}).get(model_id, {})
    return {
        "model_id": model_id,
        "model_version": str(registry_model.get("version", "1")),
        "dataset_id": dataset_id,
        "threshold_quantile": settings.anomaly_threshold_quantile,
        "thresholds": _detection_thresholds(model_id),
        "preprocessing": {
            "window_size": preprocessing["window_size"],
            "window_stride": preprocessing["stride"],
        },
    }


def _threshold_point(
    threshold: float,
    scores: np.ndarray,
    y_true: np.ndarray | None,
) -> dict[str, Any]:
    flags = scores > threshold
    point: dict[str, Any] = {
        "threshold": float(threshold),
        "flagged": int(np.sum(flags)),
        "flagged_rate": float(np.mean(flags)) if len(flags) else 0.0,
    }
    if y_true is not None:
        predicted = flags.astype(int)
        tp = int(np.sum((y_true == 1) & (predicted == 1)))
        fp = int(np.sum((y_true == 0) & (predicted == 1)))
        fn = int(np.sum((y_true == 1) & (predicted == 0)))
        tn = int(np.sum((y_true == 0) & (predicted == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        point.update(
            {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
                "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
            }
        )
    return point


def threshold_sweep_payload(
    session: Session,
    run_id: int,
    points: int = 19,
) -> dict[str, Any]:
    """Return detection metrics across a grid of score thresholds."""
    experiment = _detection_experiment(session, run_id)
    record = _experiment_dataset(session, experiment)
    model_id = str(experiment.model_id or "pca")
    df = dataset_service.load_record_dataframe(record)

    labeled = _has_labels(df)
    test_mask = (df["split"] == "test").to_numpy() if labeled else np.zeros(len(df), dtype=bool)
    subset = df.loc[test_mask] if bool(test_mask.any()) else df
    result = score_dataframe(subset, model_id)
    scores = result.scores.astype(np.float64)

    y_true: np.ndarray | None = None
    eval_scores = scores
    if labeled:
        in_scope = ((subset["fault_id"] == 0) | (subset["time_offset"] >= 0)).to_numpy()
        eval_scores = scores[in_scope]
        y_true = (subset.loc[in_scope, "fault_id"].to_numpy() != 0).astype(int)

    grid_count = max(5, min(int(points), 99))
    quantiles = np.linspace(*THRESHOLD_SWEEP_QUANTILE_RANGE, grid_count)
    default_threshold = _detection_thresholds(model_id)["score"]
    candidates = [float(value) for value in np.quantile(eval_scores, quantiles)]
    candidates.append(default_threshold)
    thresholds = sorted({round(value, 6) for value in candidates})

    return {
        "run_id": experiment.id,
        "model_id": model_id,
        "labeled": y_true is not None,
        "evaluated_samples": int(len(eval_scores)),
        "default_threshold": float(default_threshold),
        "points": [_threshold_point(value, eval_scores, y_true) for value in thresholds],
    }


def run_detection(
    session: Session,
    model_id: str,
    dataset_id: int | None = None,
) -> Experiment:
    """Run an anomaly detection model on a dataset and persist the result."""
    record = _resolve_dataset(session, dataset_id)
    df = dataset_service.load_record_dataframe(record)
    started = time.perf_counter()
    result = score_dataframe(df, model_id)
    elapsed = time.perf_counter() - started
    summary, metrics = summarize_detection(df, model_id, result)
    dataset_meta = dataset_service.dataset_to_dict(record)
    dataset_meta.pop("created_at", None)
    summary["dataset"] = dataset_meta

    experiment = Experiment(
        name=f"{model_id} detection on {record.name}",
        kind="detection",
        dataset_id=record.id,
        model_id=model_id,
        config=_detection_config(model_id, record.id),
        summary=summary,
        metrics=metrics,
        execution_seconds=elapsed,
    )
    session.add(experiment)
    session.commit()
    session.refresh(experiment)
    return experiment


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


def _detection_experiment(session: Session, run_id: int) -> Experiment:
    experiment = session.get(Experiment, run_id)
    if experiment is None or experiment.kind != "detection":
        raise LookupError(f"Detection run {run_id} not found")
    return experiment


def _experiment_dataset(session: Session, experiment: Experiment) -> DatasetRecord:
    if experiment.dataset_id is None:
        raise LookupError("Detection run has no dataset")
    record = dataset_service.get_dataset_record(session, experiment.dataset_id)
    if record is None:
        raise LookupError("Dataset for detection run not found")
    return record


def scores_payload(
    session: Session,
    run_id: int,
    simulation_run: int | None = None,
) -> dict[str, Any]:
    """Return per-sample scores/flags for one simulation run."""
    experiment = _detection_experiment(session, run_id)
    record = _experiment_dataset(session, experiment)
    model_id = str(experiment.model_id or "pca")
    df = dataset_service.load_record_dataframe(record)

    if simulation_run is None:
        faulty = df[(df["split"] == "test") & (df["fault_id"] != 0)] if _has_labels(df) else df
        source = faulty if not faulty.empty else df
        selected_run = int(source["run_id"].iloc[0])
    else:
        selected_run = int(simulation_run)

    run_df = df[df["run_id"] == selected_run].sort_values("sample")
    if run_df.empty:
        raise LookupError(f"Run {selected_run} not found")
    if len(run_df) > SCORE_POINT_LIMIT:
        run_df = run_df.iloc[:SCORE_POINT_LIMIT]

    result = score_dataframe(run_df, model_id)
    records: list[dict[str, Any]] = []
    t2_values = _optional_list(result.t2, len(run_df))
    spe_values = _optional_list(result.spe, len(run_df))
    for position, (_, row) in enumerate(run_df.iterrows()):
        records.append(
            {
                "sample": int(row["sample"]),
                "time_offset": int(row.get("time_offset", row["sample"])),
                "fault_id": int(row.get("fault_id", 0)),
                "fault_type": str(row.get("fault_type", "normal")),
                "operating_mode": str(row.get("operating_mode", "unknown")),
                "score": float(result.scores[position]),
                "flag": bool(result.flags[position]),
                "t2": t2_values[position],
                "spe": spe_values[position],
            }
        )
    return {
        "run_id": experiment.id,
        "model_id": model_id,
        "simulation_run": selected_run,
        "samples": records,
    }


def observations_payload(
    session: Session,
    run_id: int,
    limit: int = 50,
) -> dict[str, Any]:
    """Return the highest-scoring flagged observations."""
    experiment = _detection_experiment(session, run_id)
    record = _experiment_dataset(session, experiment)
    model_id = str(experiment.model_id or "pca")
    df = dataset_service.load_record_dataframe(record)

    scope = (df["split"] == "test").to_numpy() if _has_labels(df) else np.ones(len(df), dtype=bool)
    subset = df.loc[scope]
    if subset.empty:
        subset = df
    result = score_dataframe(subset, model_id)
    flagged = np.where(result.flags)[0]
    order = flagged[np.argsort(-result.scores[flagged])][: max(1, min(limit, 200))]

    sensors = list(model_service.get_scaler().features)
    t2_values = _optional_list(result.t2, len(subset))
    spe_values = _optional_list(result.spe, len(subset))
    observations: list[dict[str, Any]] = []
    for index in order:
        position = int(index)
        row = subset.iloc[position]
        observations.append(
            {
                "run_id": int(row.get("run_id", 0)),
                "sample": int(row["sample"]),
                "operating_mode": str(row.get("operating_mode", "unknown")),
                "fault_id": int(row.get("fault_id", 0)),
                "fault_type": str(row.get("fault_type", "normal")),
                "score": float(result.scores[position]),
                "t2": t2_values[position],
                "spe": spe_values[position],
                "sensors": {name: float(row[name]) for name in sensors},
            }
        )
    return {
        "run_id": experiment.id,
        "model_id": model_id,
        "count": len(observations),
        "observations": observations,
    }


def fault_label(fault_id: int) -> dict[str, Any]:
    """Return id/name/family for a fault id."""
    return {
        "fault_id": fault_id,
        "fault_name": fault_name(fault_id),
        "fault_family": fault_family(fault_id),
    }
