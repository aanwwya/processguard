"""Dataset endpoints: listing, summaries, time series, and CSV upload."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import SessionDep
from app.db.models import DatasetRecord
from app.schemas.responses import DatasetOut
from app.services import dataset_service
from app.services.data_loader import DatasetError

router = APIRouter(prefix="/datasets", tags=["datasets"])

RunIdQuery = Annotated[int | None, Query(description="Simulation run to plot")]
SensorsQuery = Annotated[
    str | None, Query(description="Comma-separated sensor names")
]
LimitQuery = Annotated[int, Query(ge=1, le=500)]


def _get_record(session: Session, dataset_id: int) -> DatasetRecord:
    record = dataset_service.get_dataset_record(session, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
    return record


@router.post("/upload", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    file: Annotated[UploadFile, File()],
    session: SessionDep,
) -> dict[str, Any]:
    """Validate an uploaded CSV and store it as a reusable dataset."""
    content = await file.read()
    try:
        record = dataset_service.save_uploaded_csv(
            session, file.filename or "upload.csv", content
        )
    except DatasetError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return dataset_service.dataset_to_dict(record)


@router.get("", response_model=list[DatasetOut])
def list_datasets(session: SessionDep) -> list[dict[str, Any]]:
    """List every registered dataset."""
    records = dataset_service.list_datasets(session)
    return [dataset_service.dataset_to_dict(record) for record in records]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, session: SessionDep) -> dict[str, Any]:
    """Return metadata for one dataset."""
    record = _get_record(session, dataset_id)
    return dataset_service.dataset_to_dict(record)


@router.get("/{dataset_id}/summary")
def dataset_summary(dataset_id: int, session: SessionDep) -> dict[str, Any]:
    """Return descriptive statistics for the dataset explorer."""
    record = _get_record(session, dataset_id)
    return dataset_service.summary_payload(record)


@router.get("/{dataset_id}/sensors")
def dataset_sensors(dataset_id: int, session: SessionDep) -> dict[str, Any]:
    """Return per-sensor statistics."""
    record = _get_record(session, dataset_id)
    return dataset_service.sensors_payload(record)


@router.get("/{dataset_id}/runs")
def dataset_runs(dataset_id: int, session: SessionDep) -> dict[str, Any]:
    """Return per-run metadata for run selection."""
    record = _get_record(session, dataset_id)
    return dataset_service.runs_payload(record)


@router.get("/{dataset_id}/timeseries")
def dataset_timeseries(
    dataset_id: int,
    session: SessionDep,
    run_id: RunIdQuery = None,
    sensors: SensorsQuery = None,
) -> dict[str, Any]:
    """Return one simulation run's sensor readings for charting."""
    record = _get_record(session, dataset_id)
    selected = (
        [name.strip() for name in sensors.split(",") if name.strip()] if sensors else None
    )
    try:
        return dataset_service.timeseries_payload(record, run_id, selected)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{dataset_id}/records")
def dataset_records(
    dataset_id: int,
    session: SessionDep,
    limit: LimitQuery = 50,
) -> dict[str, Any]:
    """Return the first rows of the dataset as a table."""
    record = _get_record(session, dataset_id)
    return dataset_service.sample_records(record, limit)
