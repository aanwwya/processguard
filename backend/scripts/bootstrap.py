"""One-command, idempotent setup: data → artifacts → database → demo runs.

Usage::

    python -m scripts.bootstrap          # only do missing steps
    python -m scripts.bootstrap --force  # regenerate data and retrain models
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from sqlalchemy import select

from app.config import settings
from app.db.database import SessionLocal
from app.db.models import Experiment
from app.db.seed import seed_database
from app.logging_config import configure_logging
from app.ml.registry import (
    ISOLATION_FOREST_ARTIFACT,
    METRICS_JSON,
    PCA_ARTIFACT,
    RANDOM_FOREST_ARTIFACT,
    REGISTRY_JSON,
    XGBOOST_ARTIFACT,
    artifact_exists,
)
from app.services import anomaly_service, diagnosis_service, model_service
from app.simulator.generate import generate_dataset, write_dataset

logger = logging.getLogger("bootstrap")

REQUIRED_ARTIFACTS = (
    PCA_ARTIFACT,
    ISOLATION_FOREST_ARTIFACT,
    RANDOM_FOREST_ARTIFACT,
    XGBOOST_ARTIFACT,
    REGISTRY_JSON,
    METRICS_JSON,
)


def ensure_dataset(force: bool = False) -> Path:
    """Generate the simulator dataset if it is missing or ``force`` is set."""
    if settings.dataset_path.exists() and not force:
        logger.info("Dataset already exists: %s", settings.dataset_path)
        return settings.dataset_path
    started = time.perf_counter()
    logger.info(
        "Generating simulated dataset (seed=%s, runs/scenario=%s, samples/run=%s)",
        settings.simulator_seed,
        settings.runs_per_scenario,
        settings.samples_per_run,
    )
    dataset = generate_dataset(
        seed=settings.simulator_seed,
        runs_per_scenario=settings.runs_per_scenario,
        samples_per_run=settings.samples_per_run,
        onset=settings.fault_onset,
    )
    dataset_path, _ = write_dataset(dataset, settings.processed_dir)
    logger.info(
        "Wrote %d rows in %.1fs to %s",
        len(dataset),
        time.perf_counter() - started,
        dataset_path,
    )
    return dataset_path


def ensure_artifacts(force: bool = False) -> None:
    """Train models if any artifact is missing or ``force`` is set."""
    if not force and all(artifact_exists(name) for name in REQUIRED_ARTIFACTS):
        logger.info("Model artifacts already exist in %s", settings.artifacts_dir)
        return
    from scripts.train_all import train_all

    logger.info("Training models (this takes a couple of minutes)...")
    started = time.perf_counter()
    train_all()
    logger.info("Training finished in %.1fs", time.perf_counter() - started)


def seed_demo_runs(force: bool = False) -> None:
    """Create a few example experiments so the UI is not empty on first launch."""
    with SessionLocal() as session:
        if not force and session.scalars(select(Experiment).limit(1)).first() is not None:
            logger.info("Experiments already present; skipping demo runs")
            return
        logger.info("Running demo detection and diagnosis experiments...")
        anomaly_service.run_detection(session, model_id="pca")
        anomaly_service.run_detection(session, model_id="isolation_forest")
        diagnosis_service.run_diagnosis(session, model_id="xgboost")


def bootstrap(force: bool = False) -> None:
    """Run every setup step in order (idempotent unless ``force``)."""
    settings.ensure_directories()
    ensure_dataset(force)
    ensure_artifacts(force)
    model_service.clear_model_cache()
    seed_database()
    seed_demo_runs()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap ProcessGuard.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate the dataset and retrain all models.",
    )
    args = parser.parse_args()
    configure_logging()
    bootstrap(force=args.force)
    print("ProcessGuard bootstrap complete.")


if __name__ == "__main__":
    main()
