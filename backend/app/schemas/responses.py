"""Pydantic models for API requests and responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetOut(BaseModel):
    id: int
    name: str
    source: str
    rows: int
    runs: int
    sensors: int
    split_counts: dict[str, int] = Field(default_factory=dict)
    created_at: datetime


class DetectionRequest(BaseModel):
    model_id: Literal["pca", "isolation_forest"] = "pca"
    dataset_id: int | None = None


class DetectionRunOut(BaseModel):
    run_id: int
    model_id: str | None
    dataset_id: int | None
    name: str
    config: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any]
    metrics: dict[str, Any]
    execution_seconds: float
    created_at: datetime


class DiagnosisRequest(BaseModel):
    model_id: Literal["random_forest", "xgboost"] = "xgboost"
    dataset_id: int | None = None
    simulation_run: int | None = None
    window_start: int | None = None


class DiagnosisOut(BaseModel):
    run_id: int
    result: dict[str, Any]
    execution_seconds: float
    created_at: datetime


class ModelOut(BaseModel):
    id: str
    name: str
    task: str
    version: str
    artifact: str
    artifact_bytes: int
    training_seconds: float
    trained_at: str | None = None
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


class ExperimentCreate(BaseModel):
    kind: Literal["detection", "diagnosis"]
    model_id: str
    dataset_id: int | None = None
    simulation_run: int | None = None
    window_start: int | None = None


class BenchmarkOut(BaseModel):
    id: int
    suite: str
    environment: dict[str, Any]
    results: dict[str, Any]
    created_at: datetime


class ExperimentOut(BaseModel):
    id: int
    name: str
    kind: str
    dataset_id: int | None
    model_id: str | None
    config: dict[str, Any]
    summary: dict[str, Any]
    metrics: dict[str, Any]
    execution_seconds: float
    created_at: datetime
