"""Anomaly detection endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.deps import SessionDep
from app.api.serializers import detection_run_to_dict
from app.db.models import Experiment
from app.schemas.responses import DetectionRequest, DetectionRunOut
from app.services import anomaly_service

router = APIRouter(prefix="/detection", tags=["detection"])

SimulationRunQuery = Annotated[int | None, Query(description="Simulation run to score")]
LimitQuery = Annotated[int, Query(ge=1, le=200)]


def _get_detection_experiment(session: Session, run_id: int) -> Experiment:
    experiment = session.get(Experiment, run_id)
    if experiment is None or experiment.kind != "detection":
        raise HTTPException(status_code=404, detail=f"Detection run {run_id} not found")
    return experiment


@router.post("/run", response_model=DetectionRunOut, status_code=201)
def run_detection(
    request: DetectionRequest,
    session: SessionDep,
) -> dict[str, Any]:
    """Run PCA or Isolation Forest detection over a dataset."""
    try:
        experiment = anomaly_service.run_detection(
            session, model_id=request.model_id, dataset_id=request.dataset_id
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return detection_run_to_dict(experiment)


@router.get("/{run_id}", response_model=DetectionRunOut)
def get_detection_run(run_id: int, session: SessionDep) -> dict[str, Any]:
    """Return the stored summary for a detection run."""
    return detection_run_to_dict(_get_detection_experiment(session, run_id))


@router.get("/{run_id}/scores")
def get_scores(
    run_id: int,
    session: SessionDep,
    simulation_run: SimulationRunQuery = None,
) -> dict[str, Any]:
    """Return per-sample anomaly scores and flags for one simulation run."""
    try:
        return anomaly_service.scores_payload(session, run_id, simulation_run)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{run_id}/threshold-sweep")
def get_threshold_sweep(
    run_id: int,
    session: SessionDep,
    points: Annotated[int, Query(ge=5, le=99)] = 19,
) -> dict[str, Any]:
    """Return detection metrics across a grid of score thresholds."""
    try:
        return anomaly_service.threshold_sweep_payload(session, run_id, points)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{run_id}/observations")
def get_observations(
    run_id: int,
    session: SessionDep,
    limit: LimitQuery = 50,
) -> dict[str, Any]:
    """Return the highest-scoring flagged observations."""
    try:
        return anomaly_service.observations_payload(session, run_id, limit)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
