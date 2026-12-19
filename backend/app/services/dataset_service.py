"""Dataset management: listing, summaries, time series, and CSV uploads."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import DatasetRecord
from app.services import model_service
from app.services.data_loader import (
    META_COLUMNS,
    REQUIRED_META_COLUMNS,
    DatasetError,
    dataset_summary,
    load_dataset,
    sensor_columns,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_SPLIT = "eval"


def dataset_to_dict(record: DatasetRecord) -> dict[str, Any]:
    """Serialise a dataset record for API responses."""
    return {
        "id": record.id,
        "name": record.name,
        "source": record.source,
        "rows": record.rows,
        "runs": record.runs,
        "sensors": record.sensors,
        "split_counts": record.split_counts,
        "created_at": record.created_at,
    }


def list_datasets(session: Session) -> list[DatasetRecord]:
    """Return all datasets ordered by id."""
    return list(session.scalars(select(DatasetRecord).order_by(DatasetRecord.id)))


def get_dataset_record(session: Session, dataset_id: int) -> DatasetRecord | None:
    """Return a dataset record or ``None``."""
    return session.get(DatasetRecord, dataset_id)


def load_record_dataframe(record: DatasetRecord) -> pd.DataFrame:
    """Load the dataframe referenced by a dataset record."""
    return pd.read_parquet(record.path)


def summary_payload(record: DatasetRecord) -> dict[str, Any]:
    """Return descriptive statistics for the dataset explorer and dashboard."""
    df = load_record_dataframe(record)
    summary = dataset_summary(df)
    summary["dataset"] = dataset_to_dict(record)
    return summary


def sensors_payload(record: DatasetRecord) -> dict[str, Any]:
    """Return the sensor column list and per-sensor statistics."""
    df = load_record_dataframe(record)
    features = sensor_columns(df)
    return {
        "dataset_id": record.id,
        "sensors": [
            {
                "name": name,
                "mean": float(df[name].mean()),
                "std": float(df[name].std()),
                "min": float(df[name].min()),
                "max": float(df[name].max()),
            }
            for name in features
        ],
    }


def timeseries_payload(
    record: DatasetRecord,
    run_id: int | None = None,
    sensors: list[str] | None = None,
) -> dict[str, Any]:
    """Return one simulation run's sensor readings for charting."""
    df = load_record_dataframe(record)
    available = sensor_columns(df)

    if run_id is None:
        selected_run = int(df["run_id"].iloc[0]) if "run_id" in df.columns else 0
    else:
        selected_run = int(run_id)

    run_df = df[df["run_id"] == selected_run] if "run_id" in df.columns else df
    if run_df.empty:
        raise LookupError(f"Run {selected_run} not found in dataset {record.id}")

    chosen = [name for name in (sensors or available) if name in available]
    run_df = run_df.sort_values("sample")
    meta_candidates = ("sample", "time_offset", "fault_type", "fault_id", "operating_mode")
    meta_columns = [column for column in meta_candidates if column in run_df.columns]
    columns = meta_columns + chosen
    rows = run_df[columns].to_dict(orient="records")
    return {
        "dataset_id": record.id,
        "run_id": selected_run,
        "sensors": chosen,
        "samples": rows,
        "available_sensors": available,
    }


def sample_records(record: DatasetRecord, limit: int = 50) -> dict[str, Any]:
    """Return a small table of records for the explorer."""
    df = load_record_dataframe(record)
    head = df.head(max(1, min(limit, 500)))
    return {"columns": head.columns.tolist(), "rows": head.to_dict(orient="records")}


def runs_payload(record: DatasetRecord) -> dict[str, Any]:
    """Return per-run metadata for selecting runs in the UI."""
    df = load_record_dataframe(record)
    if "run_id" not in df.columns:
        return {"dataset_id": record.id, "runs": []}
    ordered = df.sort_values(["run_id", "sample"])
    first_rows = ordered.drop_duplicates("run_id", keep="first")
    sample_counts = df.groupby("run_id").size()
    runs = [
        {
            "run_id": int(row["run_id"]),
            "operating_mode": str(row.get("operating_mode", "unknown")),
            "fault_id": int(row.get("fault_id", 0)),
            "fault_type": str(row.get("fault_type", "normal")),
            "fault_family": str(row.get("fault_family", "normal")),
            "split": str(row.get("split", "unknown")),
            "samples": int(sample_counts.get(int(row["run_id"]), 0)),
        }
        for _, row in first_rows.iterrows()
    ]
    return {"dataset_id": record.id, "runs": runs}


def _normalise_upload(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded CSV and add missing metadata columns."""
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if df.empty:
        raise DatasetError("Uploaded CSV contains no rows")

    numeric_features = [
        column
        for column in df.columns
        if column not in META_COLUMNS and pd.api.types.is_numeric_dtype(df[column])
    ]
    if not numeric_features:
        raise DatasetError("Uploaded CSV must contain at least one numeric sensor column")

    expected = model_service.get_scaler().features
    missing = [name for name in expected if name not in df.columns]
    if missing:
        raise DatasetError(
            "Uploaded CSV is missing sensors required by the trained models: "
            + ", ".join(missing[:10])
            + ("..." if len(missing) > 10 else "")
        )

    row_count = len(df)
    defaults: dict[str, Any] = {
        "run_id": 0,
        "sample": list(range(row_count)),
        "fault_id": 0,
        "fault_type": "uploaded",
        "fault_family": "unknown",
        "operating_mode": "unknown",
        "split": UPLOAD_SPLIT,
        "time_offset": list(range(row_count)),
        "cause_sensors": "",
    }
    for column in REQUIRED_META_COLUMNS:
        if column not in df.columns:
            df[column] = defaults[column]
    return df


def save_uploaded_csv(session: Session, filename: str, content: bytes) -> DatasetRecord:
    """Validate and persist an uploaded CSV as a parquet dataset."""
    if not filename.lower().endswith(".csv"):
        raise DatasetError("Only CSV files are supported")
    if len(content) == 0:
        raise DatasetError("Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DatasetError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit")

    try:
        raw = pd.read_csv(io.BytesIO(content))
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise DatasetError(f"Could not parse CSV: {error}") from error

    df = _normalise_upload(raw)
    summary = dataset_summary(df)

    upload_dir = settings.processed_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"upload_{uuid.uuid4().hex}.parquet"
    df.to_parquet(path, index=False)

    record = DatasetRecord(
        name=Path(filename).name,
        source="upload",
        path=str(path),
        rows=summary["rows"],
        runs=summary["runs"],
        sensors=summary["sensors"],
        split_counts=summary["split_runs"],
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def simulator_dataframe() -> pd.DataFrame:
    """Return the default generated dataset."""
    return load_dataset(settings.dataset_path)
