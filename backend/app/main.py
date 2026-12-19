"""ProcessGuard FastAPI application entrypoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import (
    benchmarks,
    datasets,
    detection,
    diagnosis,
    experiments,
    models,
    overview,
)
from app.config import settings
from app.db.seed import seed_database
from app.logging_config import configure_logging
from app.ml.registry import METRICS_JSON, REGISTRY_JSON, artifact_exists

logger = logging.getLogger("processguard")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Prepare directories, seed metadata, and log readiness."""
    configure_logging()
    settings.ensure_directories()
    seed_database()
    if not (artifact_exists(REGISTRY_JSON) and artifact_exists(METRICS_JSON)):
        logger.warning(
            "Model artifacts not found in %s. Run `python -m scripts.bootstrap`.",
            settings.artifacts_dir,
        )
    yield


app = FastAPI(
    title="ProcessGuard API",
    description="Industrial process fault detection and root-cause diagnosis.",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
    overview.router,
    datasets.router,
    detection.router,
    diagnosis.router,
    models.router,
    experiments.router,
    benchmarks.router,
):
    app.include_router(router, prefix=settings.api_prefix)


@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    """Report service health and whether artifacts are ready."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": __version__,
        "models_ready": artifact_exists(REGISTRY_JSON) and artifact_exists(METRICS_JSON),
    }
