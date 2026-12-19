"""Serialisers shared by the API routers."""

from __future__ import annotations

from typing import Any

from app.db.models import Experiment


def experiment_to_dict(experiment: Experiment) -> dict[str, Any]:
    """Serialise a stored experiment."""
    return {
        "id": experiment.id,
        "name": experiment.name,
        "kind": experiment.kind,
        "dataset_id": experiment.dataset_id,
        "model_id": experiment.model_id,
        "config": experiment.config or {},
        "summary": experiment.summary or {},
        "metrics": experiment.metrics or {},
        "execution_seconds": experiment.execution_seconds,
        "created_at": experiment.created_at,
    }


def detection_run_to_dict(experiment: Experiment) -> dict[str, Any]:
    """Serialise a detection experiment using its ``run_id`` alias."""
    return {
        "run_id": experiment.id,
        "model_id": experiment.model_id,
        "dataset_id": experiment.dataset_id,
        "name": experiment.name,
        "config": experiment.config or {},
        "summary": experiment.summary or {},
        "metrics": experiment.metrics or {},
        "execution_seconds": experiment.execution_seconds,
        "created_at": experiment.created_at,
    }


def diagnosis_run_to_dict(experiment: Experiment) -> dict[str, Any]:
    """Serialise a diagnosis experiment using its ``run_id`` alias."""
    return {
        "run_id": experiment.id,
        "result": experiment.summary or {},
        "execution_seconds": experiment.execution_seconds,
        "created_at": experiment.created_at,
    }


def model_to_dict(
    model_id: str,
    model: dict[str, Any],
    trained_at: str | None = None,
) -> dict[str, Any]:
    """Serialise a model registry entry."""
    return {
        "id": model_id,
        "name": str(model.get("name", model_id)),
        "task": str(model.get("task", "unknown")),
        "version": str(model.get("version", "1")),
        "artifact": str(model.get("artifact", "")),
        "artifact_bytes": int(model.get("artifact_bytes", 0)),
        "training_seconds": float(model.get("training_seconds", 0.0)),
        "trained_at": trained_at,
        "summary_metrics": model.get("summary_metrics", {}),
    }
