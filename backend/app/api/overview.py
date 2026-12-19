"""Dashboard overview endpoint aggregating datasets, models, and runs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select

from app.api.deps import SessionDep
from app.api.serializers import (
    detection_run_to_dict,
    diagnosis_run_to_dict,
    experiment_to_dict,
    model_to_dict,
)
from app.db.models import DatasetRecord, Experiment
from app.services import dataset_service, model_service

router = APIRouter(tags=["overview"])

_OVERVIEW_CACHE: dict[int, dict[str, Any]] = {}


def _dataset_overview(record: DatasetRecord) -> dict[str, Any]:
    cached = _OVERVIEW_CACHE.get(record.id)
    if cached is not None:
        return cached
    summary = dataset_service.summary_payload(record)
    payload: dict[str, Any] = {
        "dataset": summary["dataset"],
        "rows": summary["rows"],
        "runs": summary["runs"],
        "sensors": summary["sensors"],
        "faults": summary["faults"],
        "missing_values": summary["missing_values"],
        "constant_features": summary["constant_features"],
        "split_runs": summary["split_runs"],
        "mode_counts": summary["mode_counts"],
        "fault_counts": summary["fault_counts"],
        "sensor_names": list(summary["sensor_stats"].keys()),
    }
    _OVERVIEW_CACHE[record.id] = payload
    return payload


@router.get("/overview")
def overview(session: SessionDep) -> dict[str, Any]:
    """Return everything the dashboard needs in one request."""
    records = dataset_service.list_datasets(session)
    default = next(
        (record for record in records if record.source == "simulator"),
        records[0] if records else None,
    )
    dataset_overview = _dataset_overview(default) if default is not None else None

    registry = model_service.get_registry()
    trained_at = registry.get("trained_at")
    models = [
        model_to_dict(model_id, model, trained_at)
        for model_id, model in registry.get("models", {}).items()
    ]

    metrics = model_service.get_metrics()
    evaluation = {
        key: metrics.get(key)
        for key in ("pca", "isolation_forest", "random_forest", "xgboost", "rca")
    }

    latest_detection = session.scalars(
        select(Experiment)
        .where(Experiment.kind == "detection")
        .order_by(Experiment.id.desc())
        .limit(1)
    ).first()
    latest_diagnosis = session.scalars(
        select(Experiment)
        .where(Experiment.kind == "diagnosis")
        .order_by(Experiment.id.desc())
        .limit(1)
    ).first()
    recent = list(
        session.scalars(select(Experiment).order_by(Experiment.id.desc()).limit(8))
    )
    experiment_count = session.scalar(select(func.count()).select_from(Experiment)) or 0

    return {
        "dataset": dataset_overview,
        "datasets": [dataset_service.dataset_to_dict(record) for record in records],
        "models": models,
        "evaluation": evaluation,
        "latest_detection": detection_run_to_dict(latest_detection) if latest_detection else None,
        "latest_diagnosis": diagnosis_run_to_dict(latest_diagnosis) if latest_diagnosis else None,
        "recent_experiments": [experiment_to_dict(experiment) for experiment in recent],
        "totals": {
            "datasets": len(records),
            "uploads": sum(1 for record in records if record.source == "upload"),
            "experiments": int(experiment_count),
        },
    }
