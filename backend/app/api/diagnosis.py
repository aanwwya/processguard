"""Fault diagnosis and explanation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.deps import SessionDep
from app.api.serializers import diagnosis_run_to_dict
from app.schemas.responses import DiagnosisOut, DiagnosisRequest
from app.services import diagnosis_service

router = APIRouter(prefix="/diagnosis", tags=["diagnosis"])


@router.post("/run", response_model=DiagnosisOut, status_code=201)
def run_diagnosis(request: DiagnosisRequest, session: SessionDep) -> dict[str, Any]:
    """Classify a window and explain the contributing sensors."""
    try:
        experiment = diagnosis_service.run_diagnosis(
            session,
            model_id=request.model_id,
            dataset_id=request.dataset_id,
            simulation_run=request.simulation_run,
            window_start=request.window_start,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return diagnosis_run_to_dict(experiment)


@router.get("/{run_id}", response_model=DiagnosisOut)
def get_diagnosis_run(run_id: int, session: SessionDep) -> dict[str, Any]:
    """Return one stored diagnosis."""
    experiment = diagnosis_service.get_diagnosis(session, run_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Diagnosis run {run_id} not found")
    return diagnosis_run_to_dict(experiment)


@router.get("/{run_id}/explanation")
def get_explanation(run_id: int, session: SessionDep) -> dict[str, Any]:
    """Return the explanation portion (contributors, deviations, correlations)."""
    experiment = diagnosis_service.get_diagnosis(session, run_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Diagnosis run {run_id} not found")
    return diagnosis_service.explanation_payload(experiment)
