"""Cached access to trained model artifacts and evaluation metrics."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.ml.classification import FaultClassifier
from app.ml.explainability import make_tree_explainer
from app.ml.isolation_forest import IsolationForestMonitor
from app.ml.pca_monitor import PCAMonitor
from app.ml.registry import (
    ISOLATION_FOREST_ARTIFACT,
    METRICS_JSON,
    PCA_ARTIFACT,
    PREPROCESSING_JSON,
    RANDOM_FOREST_ARTIFACT,
    REGISTRY_JSON,
    XGBOOST_ARTIFACT,
    artifact_path,
    load_artifact,
    load_json,
)
from app.services.preprocessing import ScalerState, load_config

DETECTION_MODELS = ("pca", "isolation_forest")
CLASSIFICATION_MODELS = ("random_forest", "xgboost")


@lru_cache(maxsize=1)
def get_registry() -> dict[str, Any]:
    """Return the model registry JSON."""
    return load_json(REGISTRY_JSON)


@lru_cache(maxsize=1)
def get_metrics() -> dict[str, Any]:
    """Return the detailed evaluation metrics JSON."""
    return load_json(METRICS_JSON)


@lru_cache(maxsize=1)
def get_preprocessing() -> dict[str, Any]:
    """Return the persisted preprocessing configuration."""
    return load_config(artifact_path(PREPROCESSING_JSON))


@lru_cache(maxsize=1)
def get_scaler() -> ScalerState:
    """Return the fitted scaler state."""
    return get_preprocessing()["scaler"]


@lru_cache(maxsize=1)
def get_pca() -> PCAMonitor:
    """Return the fitted PCA monitor."""
    return load_artifact(PCA_ARTIFACT)


@lru_cache(maxsize=1)
def get_isolation_forest() -> IsolationForestMonitor:
    """Return the fitted Isolation Forest monitor."""
    return load_artifact(ISOLATION_FOREST_ARTIFACT)


@lru_cache(maxsize=1)
def get_random_forest() -> FaultClassifier:
    """Return the fitted Random Forest classifier."""
    return load_artifact(RANDOM_FOREST_ARTIFACT)


@lru_cache(maxsize=1)
def get_xgboost() -> FaultClassifier:
    """Return the fitted XGBoost classifier."""
    return load_artifact(XGBOOST_ARTIFACT)


def get_classifier(model_id: str) -> FaultClassifier:
    """Return a classifier by id."""
    if model_id == "random_forest":
        return get_random_forest()
    if model_id == "xgboost":
        return get_xgboost()
    raise ValueError(f"Unknown classification model: {model_id}")


@lru_cache(maxsize=4)
def get_explainer(model_id: str) -> Any:
    """Return a cached SHAP TreeExplainer for a classifier."""
    return make_tree_explainer(get_classifier(model_id).model)


def clear_model_cache() -> None:
    """Clear all cached artifacts (useful after retraining)."""
    for cached in (
        get_registry,
        get_metrics,
        get_preprocessing,
        get_scaler,
        get_pca,
        get_isolation_forest,
        get_random_forest,
        get_xgboost,
        get_explainer,
    ):
        cached.cache_clear()
