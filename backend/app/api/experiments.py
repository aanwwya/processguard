"""Experiment history endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.api.deps import SessionDep
from app.api.serializers import experiment_to_dict
from app.db.models import Experiment
from app.schemas.responses import ExperimentCreate, ExperimentOut
from app.services import anomaly_service, diagnosis_service

router = APIRouter(prefix="/experiments", tags=["experiments"])

KindQuery = Annotated[str | None, Query(description="Filter by kind")]
LimitQuery = Annotated[int, Query(ge=1, le=200)]


@router.get("", response_model=list[ExperimentOut])
def list_experiments(
    session: SessionDep,
    kind: KindQuery = None,
    limit: LimitQuery = 50,
) -> list[dict[str, Any]]:
    """List recorded analysis runs, newest first."""
    statement = select(Experiment)
    if kind is not None:
        statement = statement.where(Experiment.kind == kind)
    statement = statement.order_by(Experiment.id.desc()).limit(limit)
    experiments = list(session.scalars(statement))
    return [experiment_to_dict(experiment) for experiment in experiments]


@router.get("/{experiment_id}", response_model=ExperimentOut)
def get_experiment(experiment_id: int, session: SessionDep) -> dict[str, Any]:
    """Return one recorded experiment."""
    experiment = session.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
    return experiment_to_dict(experiment)


@router.post("", response_model=ExperimentOut, status_code=201)
def create_experiment(
    body: ExperimentCreate,
    session: SessionDep,
) -> dict[str, Any]:
    """Run a detection or diagnosis analysis and record it."""
    try:
        if body.kind == "detection":
            experiment = anomaly_service.run_detection(
                session, model_id=body.model_id, dataset_id=body.dataset_id
            )
        else:
            experiment = diagnosis_service.run_diagnosis(
                session,
                model_id=body.model_id,
                dataset_id=body.dataset_id,
                simulation_run=body.simulation_run,
                window_start=body.window_start,
            )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return experiment_to_dict(experiment)
