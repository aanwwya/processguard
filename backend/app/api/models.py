"""Model registry and evaluation metric endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.serializers import model_to_dict
from app.schemas.responses import ModelOut
from app.services import model_service

router = APIRouter(prefix="/models", tags=["models"])

EXTRA_MODEL_METADATA: dict[str, dict[str, str]] = {
    "rca": {"name": "Root-cause ranking (deviation + SHAP)", "task": "root_cause"},
}


@router.get("", response_model=list[ModelOut])
def list_models() -> list[dict[str, Any]]:
    """List trained models from the registry."""
    registry = model_service.get_registry()
    trained_at = registry.get("trained_at")
    return [
        model_to_dict(model_id, model, trained_at)
        for model_id, model in registry.get("models", {}).items()
    ]


@router.get("/{model_id}", response_model=ModelOut)
def get_model(model_id: str) -> dict[str, Any]:
    """Return one trained model's metadata."""
    registry = model_service.get_registry()
    models = registry.get("models", {})
    if model_id not in models:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    return model_to_dict(model_id, models[model_id], registry.get("trained_at"))


@router.get("/{model_id}/metrics")
def get_model_metrics(model_id: str) -> dict[str, Any]:
    """Return detailed evaluation metrics for a model or the RCA ranking."""
    metrics = model_service.get_metrics()
    if model_id not in metrics:
        raise HTTPException(status_code=404, detail=f"Metrics for {model_id} not found")
    registry = model_service.get_registry()
    model = registry.get("models", {}).get(model_id, EXTRA_MODEL_METADATA.get(model_id, {}))
    return {
        "model_id": model_id,
        "name": str(model.get("name", model_id)),
        "task": str(model.get("task", "unknown")),
        "dataset": metrics.get("dataset", {}),
        "metrics": metrics[model_id],
    }
