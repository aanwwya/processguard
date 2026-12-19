"""Benchmark result endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.api.deps import SessionDep
from app.db.models import BenchmarkRecord
from app.schemas.responses import BenchmarkOut

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])

LimitQuery = Annotated[int, Query(ge=1, le=50)]


def _serialize(record: BenchmarkRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "suite": record.suite,
        "environment": record.environment or {},
        "results": record.results or {},
        "created_at": record.created_at,
    }


@router.get("", response_model=list[BenchmarkOut])
def list_benchmarks(session: SessionDep, limit: LimitQuery = 10) -> list[dict[str, Any]]:
    """List stored benchmark suites, newest first."""
    records = session.scalars(
        select(BenchmarkRecord).order_by(BenchmarkRecord.id.desc()).limit(limit)
    )
    return [_serialize(record) for record in records]


@router.get("/latest", response_model=BenchmarkOut)
def latest_benchmark(session: SessionDep) -> dict[str, Any]:
    """Return the most recent benchmark suite."""
    record = session.scalars(
        select(BenchmarkRecord).order_by(BenchmarkRecord.id.desc()).limit(1)
    ).first()
    if record is None:
        raise HTTPException(status_code=404, detail="No benchmark results stored yet")
    return _serialize(record)
