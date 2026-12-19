"""API integration tests using FastAPI's TestClient and an in-memory database."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.db.database import get_session
from app.db.models import Base, BenchmarkRecord, DatasetRecord, ModelRecord
from app.ml.registry import METRICS_JSON, REGISTRY_JSON, artifact_exists
from app.services import model_service
from app.simulator.spec import SENSOR_NAMES

DATASET_PATH = settings.dataset_path
ARTIFACTS_READY = (
    artifact_exists(REGISTRY_JSON)
    and artifact_exists(METRICS_JSON)
    and DATASET_PATH.exists()
)

pytestmark = pytest.mark.skipif(
    not ARTIFACTS_READY,
    reason="Run `python -m scripts.bootstrap` to generate data and artifacts first",
)


@dataclass
class ApiState:
    """Shared client plus lazily-created runs so tests stay independent."""

    client: TestClient
    detection: dict[str, Any] = field(default_factory=dict)
    diagnosis: dict[str, Any] = field(default_factory=dict)

    def detection_run(self) -> dict[str, Any]:
        if not self.detection:
            response = self.client.post("/api/detection/run", json={"model_id": "pca"})
            assert response.status_code == 201, response.text
            self.detection = response.json()
        return self.detection

    def diagnosis_run(self) -> dict[str, Any]:
        if not self.diagnosis:
            response = self.client.post("/api/diagnosis/run", json={"model_id": "xgboost"})
            assert response.status_code == 201, response.text
            self.diagnosis = response.json()
        return self.diagnosis


@pytest.fixture(scope="module")
def state(tmp_path_factory: pytest.TempPathFactory) -> Generator[ApiState, None, None]:
    model_service.clear_model_cache()
    original_processed_dir = settings.processed_dir

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with testing_session() as session:
        registry = model_service.get_registry()
        for model_id, model in registry.get("models", {}).items():
            session.add(
                ModelRecord(
                    id=model_id,
                    name=model["name"],
                    task=model["task"],
                    version=str(model.get("version", "1")),
                    artifact=str(model.get("artifact", "")),
                    artifact_bytes=int(model.get("artifact_bytes", 0)),
                    training_seconds=float(model.get("training_seconds", 0.0)),
                    summary_metrics=model.get("summary_metrics", {}),
                )
            )
        session.add(
            DatasetRecord(
                name="Simulated process (TEP-style)",
                source="simulator",
                path=str(DATASET_PATH),
                rows=234_000,
                runs=390,
                sensors=len(SENSOR_NAMES),
                split_counts={"train": 234, "val": 78, "test": 78},
            )
        )
        session.add(
            BenchmarkRecord(
                suite="test-suite",
                environment={"python": "3.12"},
                results={"sample": {"p95_ms": 1.0}},
            )
        )
        session.commit()

    settings.processed_dir = tmp_path_factory.mktemp("processed")

    def override_session() -> Generator[Session, None, None]:
        session = testing_session()
        try:
            yield session
        finally:
            session.close()

    from app.main import app

    app.dependency_overrides[get_session] = override_session
    try:
        yield ApiState(client=TestClient(app))
    finally:
        app.dependency_overrides.clear()
        settings.processed_dir = original_processed_dir
        model_service.clear_model_cache()


def _simulator_dataset_id(client: TestClient) -> int:
    response = client.get("/api/datasets")
    assert response.status_code == 200
    records = response.json()
    assert records
    return int(records[0]["id"])


def test_health(state: ApiState) -> None:
    response = state.client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["models_ready"] is True


def test_model_registry_and_metrics(state: ApiState) -> None:
    response = state.client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    assert {model["id"] for model in models} == {
        "pca",
        "isolation_forest",
        "random_forest",
        "xgboost",
    }
    assert all(model["artifact_bytes"] > 0 for model in models)

    single = state.client.get("/api/models/xgboost")
    assert single.status_code == 200
    assert single.json()["task"] == "fault_classification"

    metrics = state.client.get("/api/models/pca/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["model_id"] == "pca"
    assert "window" in body["metrics"]
    assert body["dataset"]["rows"] == 234_000

    rca = state.client.get("/api/models/rca/metrics")
    assert rca.status_code == 200
    assert "top_k_hit_rate" in rca.json()["metrics"]["deviation"]

    assert state.client.get("/api/models/unknown").status_code == 404
    assert state.client.get("/api/models/unknown/metrics").status_code == 404


def test_dataset_listing_summary_and_series(state: ApiState) -> None:
    client = state.client
    dataset_id = _simulator_dataset_id(client)

    single = client.get(f"/api/datasets/{dataset_id}")
    assert single.status_code == 200
    assert single.json()["source"] == "simulator"

    summary = client.get(f"/api/datasets/{dataset_id}/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["rows"] == 234_000
    assert body["sensors"] == len(SENSOR_NAMES)
    assert body["missing_values"] == 0
    assert body["constant_features"] == []
    assert body["split_runs"] == {"test": 78, "train": 234, "val": 78}

    sensors = client.get(f"/api/datasets/{dataset_id}/sensors")
    assert sensors.status_code == 200
    assert len(sensors.json()["sensors"]) == len(SENSOR_NAMES)

    series = client.get(
        f"/api/datasets/{dataset_id}/timeseries",
        params={"run_id": 0, "sensors": SENSOR_NAMES[0]},
    )
    assert series.status_code == 200
    payload = series.json()
    assert payload["sensors"] == [SENSOR_NAMES[0]]
    assert payload["run_id"] == 0
    assert len(payload["samples"]) == 600
    assert SENSOR_NAMES[0] in payload["samples"][0]
    assert "sample" in payload["samples"][0]

    records = client.get(f"/api/datasets/{dataset_id}/records", params={"limit": 5})
    assert records.status_code == 200
    assert len(records.json()["rows"]) == 5

    runs = client.get(f"/api/datasets/{dataset_id}/runs")
    assert runs.status_code == 200
    run_list = runs.json()["runs"]
    assert len(run_list) == 390
    assert {"run_id", "operating_mode", "fault_id", "fault_type", "split", "samples"} <= set(
        run_list[0]
    )
    assert {entry["split"] for entry in run_list} == {"train", "val", "test"}
    assert all(entry["samples"] == 600 for entry in run_list[:10])

    assert client.get("/api/datasets/999999").status_code == 404
    assert client.get("/api/datasets/999999/summary").status_code == 404
    assert (
        client.get(
            f"/api/datasets/{dataset_id}/timeseries", params={"run_id": 999999}
        ).status_code
        == 404
    )


def test_upload_csv(state: ApiState) -> None:
    client = state.client
    frame = pd.read_parquet(DATASET_PATH)
    csv_bytes = frame[list(SENSOR_NAMES)].head(15).to_csv(index=False).encode("utf-8")

    response = client.post(
        "/api/datasets/upload",
        files={"file": ("upload_sample.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["name"] == "upload_sample.csv"
    assert payload["source"] == "upload"
    assert payload["rows"] == 15
    assert payload["sensors"] == len(SENSOR_NAMES)
    assert payload["split_counts"] == {"eval": 1}

    bad_csv = b"foo,bar\n1,2\n"
    bad = client.post(
        "/api/datasets/upload", files={"file": ("bad.csv", bad_csv, "text/csv")}
    )
    assert bad.status_code == 422

    wrong_type = client.post(
        "/api/datasets/upload", files={"file": ("data.txt", csv_bytes, "text/plain")}
    )
    assert wrong_type.status_code == 422

    empty = client.post(
        "/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")}
    )
    assert empty.status_code == 422


def test_detection_run_and_results(state: ApiState) -> None:
    payload = state.detection_run()
    client = state.client
    run_id = payload["run_id"]
    assert payload["model_id"] == "pca"
    assert payload["summary"]["total_samples"] == 234_000
    assert 0.0 <= payload["summary"]["anomaly_rate"] <= 1.0
    assert "point" in payload["metrics"]
    assert "f1" in payload["metrics"]["point"]
    assert "per_fault_detection_rate" in payload["metrics"]
    assert payload["execution_seconds"] > 0

    fetched = client.get(f"/api/detection/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["summary"]["total_samples"] == 234_000

    scores = client.get(f"/api/detection/{run_id}/scores")
    assert scores.status_code == 200
    score_payload = scores.json()
    assert score_payload["simulation_run"] >= 0
    assert 0 < len(score_payload["samples"]) <= 2000
    first = score_payload["samples"][0]
    assert {"sample", "score", "flag", "t2", "spe"} <= set(first)

    observations = client.get(
        f"/api/detection/{run_id}/observations", params={"limit": 5}
    )
    assert observations.status_code == 200
    obs_payload = observations.json()
    assert 1 <= obs_payload["count"] <= 5
    assert set(obs_payload["observations"][0]["sensors"]) == set(SENSOR_NAMES)

    sweep = client.get(f"/api/detection/{run_id}/threshold-sweep")
    assert sweep.status_code == 200
    sweep_payload = sweep.json()
    assert sweep_payload["labeled"] is True
    assert sweep_payload["model_id"] == "pca"
    assert sweep_payload["default_threshold"] == 1.0
    assert sweep_payload["evaluated_samples"] > 0
    points = sweep_payload["points"]
    assert len(points) >= 5
    assert [point["threshold"] for point in points] == sorted(
        point["threshold"] for point in points
    )
    assert {
        "threshold",
        "flagged",
        "flagged_rate",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
        "true_positives",
        "false_positives",
        "false_negatives",
        "true_negatives",
    } <= set(points[0])
    default_point = next(
        point for point in points if point["threshold"] == sweep_payload["default_threshold"]
    )
    assert default_point["true_positives"] == payload["metrics"]["point"]["true_positives"]
    assert default_point["false_positives"] == payload["metrics"]["point"]["false_positives"]
    assert payload["config"]["thresholds"]["t2"] > 0
    assert payload["config"]["threshold_quantile"] == 0.99

    assert client.get("/api/detection/999999").status_code == 404
    assert client.get(f"/api/detection/{run_id}/scores?simulation_run=999999").status_code == 404
    invalid_model = client.post("/api/detection/run", json={"model_id": "xgboost"})
    assert invalid_model.status_code == 422


def test_diagnosis_run_and_explanation(state: ApiState) -> None:
    payload = state.diagnosis_run()
    client = state.client
    run_id = payload["run_id"]
    result = payload["result"]

    prediction = result["prediction"]
    assert prediction["fault_id"] != 0
    assert isinstance(prediction["fault_name"], str)
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert result["ground_truth"]["fault_id"] != 0

    assert len(result["class_probabilities"]) == 13
    probabilities = [entry["probability"] for entry in result["class_probabilities"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert 1 <= len(result["top_contributors"]) <= 10
    assert 1 <= len(result["deviations"]) <= 12
    assert isinstance(result["correlated_changes"], list)
    assert result["window"]["window_size"] == 30
    assert result["window"]["window_end"] == result["window"]["window_start"] + 29
    assert payload["execution_seconds"] > 0

    fetched = client.get(f"/api/diagnosis/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["result"]["window"] == result["window"]

    explanation = client.get(f"/api/diagnosis/{run_id}/explanation")
    assert explanation.status_code == 200
    body = explanation.json()
    assert body["run_id"] == run_id
    assert body["top_contributors"] == result["top_contributors"]
    assert body["deviations"] == result["deviations"]
    assert "caution" in body

    runtime_error = client.post("/api/diagnosis/run", json={"simulation_run": 999999})
    assert runtime_error.status_code == 404
    invalid_model = client.post("/api/diagnosis/run", json={"model_id": "pca"})
    assert invalid_model.status_code == 422
    assert client.get("/api/diagnosis/999999").status_code == 404
    assert client.get("/api/diagnosis/999999/explanation").status_code == 404


def test_experiments_history_and_creation(state: ApiState) -> None:
    client = state.client
    detection = state.detection_run()
    diagnosis = state.diagnosis_run()

    listing = client.get("/api/experiments")
    assert listing.status_code == 200
    ids = {experiment["id"] for experiment in listing.json()}
    assert {detection["run_id"], diagnosis["run_id"]} <= ids

    filtered = client.get("/api/experiments", params={"kind": "diagnosis"})
    assert filtered.status_code == 200
    assert {experiment["kind"] for experiment in filtered.json()} == {"diagnosis"}

    single = client.get(f"/api/experiments/{diagnosis['run_id']}")
    assert single.status_code == 200
    assert single.json()["kind"] == "diagnosis"

    created = client.post(
        "/api/experiments", json={"kind": "diagnosis", "model_id": "random_forest"}
    )
    assert created.status_code == 201, created.text
    created_payload = created.json()
    assert created_payload["kind"] == "diagnosis"
    assert created_payload["config"]["model_id"] == "random_forest"
    assert created_payload["config"]["window_size"] == 30
    assert created_payload["config"]["unknown_probability_threshold"] == 0.5
    assert created_payload["summary"]["prediction"]["unknown_threshold"] == 0.5

    invalid_kind = client.post(
        "/api/experiments", json={"kind": "training", "model_id": "pca"}
    )
    assert invalid_kind.status_code == 422
    invalid_model = client.post(
        "/api/experiments", json={"kind": "detection", "model_id": "not-a-model"}
    )
    assert invalid_model.status_code == 422
    assert client.get("/api/experiments/999999").status_code == 404


def test_benchmarks_endpoints(state: ApiState) -> None:
    client = state.client
    listing = client.get("/api/benchmarks")
    assert listing.status_code == 200
    records = listing.json()
    assert len(records) == 1
    assert records[0]["suite"] == "test-suite"

    latest = client.get("/api/benchmarks/latest")
    assert latest.status_code == 200
    assert latest.json()["results"]["sample"]["p95_ms"] == 1.0


def test_overview(state: ApiState) -> None:
    client = state.client
    state.detection_run()
    state.diagnosis_run()
    response = client.get("/api/overview")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"]["rows"] == 234_000
    assert payload["dataset"]["sensors"] == len(SENSOR_NAMES)
    assert len(payload["models"]) == 4
    assert payload["latest_detection"] is not None
    assert payload["latest_diagnosis"] is not None
    assert payload["totals"]["experiments"] >= 2
    assert set(payload["evaluation"]) == {
        "pca",
        "isolation_forest",
        "random_forest",
        "xgboost",
        "rca",
    }
