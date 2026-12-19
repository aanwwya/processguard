"""Artifact registry: save/load fitted models, configs, and metrics.

Large objects (models, metadata) live on the filesystem; the database only stores
their metadata and paths.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from app.config import settings

PREPROCESSING_JSON = "preprocessing.json"
REGISTRY_JSON = "model_registry.json"
METRICS_JSON = "metrics.json"
PCA_ARTIFACT = "pca_monitor.joblib"
ISOLATION_FOREST_ARTIFACT = "isolation_forest.joblib"
RANDOM_FOREST_ARTIFACT = "random_forest.joblib"
XGBOOST_ARTIFACT = "xgboost.joblib"

ARTIFACT_BY_MODEL_ID: dict[str, str] = {
    "pca": PCA_ARTIFACT,
    "isolation_forest": ISOLATION_FOREST_ARTIFACT,
    "random_forest": RANDOM_FOREST_ARTIFACT,
    "xgboost": XGBOOST_ARTIFACT,
}


def artifact_path(name: str) -> Path:
    """Return the absolute path of a named artifact."""
    return settings.artifacts_dir / name


def save_artifact(name: str, payload: Any) -> int:
    """Persist a joblib artifact and return its size in bytes."""
    path = artifact_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path.stat().st_size


def load_artifact(name: str) -> Any:
    """Load a joblib artifact."""
    return joblib.load(artifact_path(name))


def save_json(name: str, payload: Any) -> None:
    """Write a JSON artifact."""
    path = artifact_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(name: str) -> dict[str, Any]:
    """Read a JSON artifact as a dictionary."""
    path = artifact_path(name)
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_exists(name: str) -> bool:
    """Return whether a named artifact exists on disk."""
    return artifact_path(name).exists()


def artifacts_ready() -> bool:
    """Return whether all model artifacts and the registry exist."""
    required = [
        PREPROCESSING_JSON,
        REGISTRY_JSON,
        METRICS_JSON,
        *ARTIFACT_BY_MODEL_ID.values(),
    ]
    return all(artifact_exists(name) for name in required)


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()
