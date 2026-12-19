"""Seed the SQLite database from trained artifacts and the generated dataset."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.database import SessionLocal, init_db
from app.db.models import DatasetRecord, ModelRecord
from app.ml.registry import REGISTRY_JSON, artifact_exists, load_json
from app.services.data_loader import DatasetError, dataset_summary, load_dataset


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _seed_models(session: Session) -> None:
    if not artifact_exists(REGISTRY_JSON):
        return
    registry = load_json(REGISTRY_JSON)
    trained_at = _parse_datetime(registry.get("trained_at"))
    for model_id, model in registry.get("models", {}).items():
        record = session.get(ModelRecord, model_id)
        if record is None:
            record = ModelRecord(id=model_id, name=model["name"], task=model["task"])
            session.add(record)
        record.name = model["name"]
        record.task = model["task"]
        record.version = str(model.get("version", "1"))
        record.artifact = model.get("artifact", "")
        record.artifact_bytes = int(model.get("artifact_bytes", 0))
        record.training_seconds = float(model.get("training_seconds", 0.0))
        record.summary_metrics = model.get("summary_metrics", {})
        if trained_at is not None:
            record.trained_at = trained_at


def _seed_dataset(session: Session) -> None:
    if not settings.dataset_path.exists():
        return
    existing = session.scalar(
        select(DatasetRecord).where(DatasetRecord.path == str(settings.dataset_path))
    )
    if existing is not None:
        return
    try:
        df = load_dataset(settings.dataset_path)
    except DatasetError:
        return
    summary = dataset_summary(df)
    session.add(
        DatasetRecord(
            name="Simulated process (TEP-style)",
            source="simulator",
            path=str(settings.dataset_path),
            rows=summary["rows"],
            runs=summary["runs"],
            sensors=summary["sensors"],
            split_counts=summary["split_runs"],
        )
    )


def seed_database() -> None:
    """Create tables and seed model/dataset metadata (idempotent)."""
    init_db()
    with SessionLocal() as session:
        _seed_models(session)
        _seed_dataset(session)
        session.commit()
