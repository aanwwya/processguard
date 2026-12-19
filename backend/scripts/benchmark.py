"""Measure inference latency, throughput, memory, and artifact sizes.

Usage::

    python -m scripts.benchmark

Results are printed, stored in the ``benchmarks`` table, saved to
``artifacts/benchmark_results.json``, and rendered into ``docs/benchmarks.md``.
"""

from __future__ import annotations

import logging
import os
import platform
import time
from collections.abc import Callable
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from app.config import settings
from app.db.database import SessionLocal, init_db
from app.db.models import BenchmarkRecord
from app.logging_config import configure_logging
from app.ml.registry import save_json, utc_now_iso
from app.services import anomaly_service, model_service
from app.services.data_loader import load_dataset
from app.services.preprocessing import build_windows, window_feature_matrix

logger = logging.getLogger("benchmark")

BATCH_ROWS = 5000
SINGLE_REPETITIONS = 50
SHAP_SINGLE_REPETITIONS = 10
SHAP_BATCH_ROWS = 10
BATCH_REPETITIONS = 3
SINGLE_P95_TARGET_MS = 100.0

DOCS_PATH = Path(__file__).resolve().parents[2] / "docs" / "benchmarks.md"
RESULTS_NAME = "benchmark_results.json"

MEMORY_SAMPLES: list[float] = []


def _rss_mb() -> float:
    memory = psutil.Process().memory_info().rss / (1024 * 1024)
    MEMORY_SAMPLES.append(memory)
    return memory


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def _environment() -> dict[str, Any]:
    virtual = psutil.virtual_memory()
    return {
        "generated_at": utc_now_iso(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_logical": os.cpu_count(),
        "memory_gb": round(virtual.total / (1024**3), 1),
        "packages": {
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit-learn": _package_version("scikit-learn"),
            "xgboost": _package_version("xgboost"),
            "shap": _package_version("shap"),
        },
    }


def _measure_ms(
    fn: Callable[[], Any],
    repetitions: int = SINGLE_REPETITIONS,
) -> dict[str, float]:
    """Return latency percentiles (milliseconds) over repeated calls."""
    for _ in range(min(3, repetitions)):
        fn()
    timings: list[float] = []
    for _ in range(repetitions):
        started = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(timings, dtype=np.float64)
    _rss_mb()
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": float(values.mean()),
        "repetitions": repetitions,
    }


def _measure_batch(
    fn: Callable[[], Any],
    rows: int,
    repetitions: int = BATCH_REPETITIONS,
) -> dict[str, float]:
    """Return batch latency and throughput (best of ``repetitions`` runs)."""
    fn()
    best_seconds = float("inf")
    for _ in range(repetitions):
        started = time.perf_counter()
        fn()
        best_seconds = min(best_seconds, time.perf_counter() - started)
    _rss_mb()
    return {
        "rows": rows,
        "seconds": best_seconds,
        "rows_per_second": rows / best_seconds if best_seconds > 0 else 0.0,
        "ms_per_row": best_seconds * 1000.0 / rows if rows else 0.0,
    }


def _model_meta(model_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
    registry = model_service.get_registry()["models"].get(model_id, {})
    timings = metrics.get("timings", {})
    return {
        "name": str(registry.get("name", model_id)),
        "task": str(registry.get("task", "unknown")),
        "artifact_bytes": int(registry.get("artifact_bytes", 0)),
        "training_seconds": float(timings.get(f"{model_id}_fit_seconds", 0.0)),
    }


def _benchmark_detection(
    model_id: str,
    df: pd.DataFrame,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    test_df = df[df["split"] == "test"]
    batch_df = test_df.iloc[:BATCH_ROWS]
    single_df = batch_df.iloc[[0]]
    single = _measure_ms(lambda: anomaly_service.score_dataframe(single_df, model_id))
    batch = _measure_batch(
        lambda: anomaly_service.score_dataframe(batch_df, model_id), len(batch_df)
    )
    return {
        **_model_meta(model_id, metrics),
        "single": single,
        "batch": batch,
    }


def _benchmark_classification(
    model_id: str,
    windows_test: np.ndarray,
    scaler_features: list[str],
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    classifier = model_service.get_classifier(model_id)
    X_windows, _ = window_feature_matrix(windows_test, scaler_features)

    def classify_one() -> np.ndarray:
        features, _ = window_feature_matrix(windows_test[:1], scaler_features)
        return classifier.predict_proba(features)

    single = _measure_ms(classify_one)
    batch = _measure_batch(lambda: classifier.predict_proba(X_windows), len(X_windows))
    return (
        {
            **_model_meta(model_id, metrics),
            "single": single,
            "batch": batch,
        },
        X_windows,
    )


def _benchmark_explanation(
    model_id: str,
    X_windows: np.ndarray,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    classifier = model_service.get_classifier(model_id)
    explainer = model_service.get_explainer(model_id)
    from app.ml.explainability import shap_values_for_classifier

    single = _measure_ms(
        lambda: shap_values_for_classifier(classifier, X_windows[:1], explainer),
        repetitions=SHAP_SINGLE_REPETITIONS,
    )
    batch_X = X_windows[:SHAP_BATCH_ROWS]
    batch = _measure_batch(
        lambda: shap_values_for_classifier(classifier, batch_X, explainer),
        len(batch_X),
        repetitions=1,
    )
    return {
        "name": str(model_service.get_registry()["models"].get(model_id, {}).get("name", model_id)),
        "single": single,
        "batch": batch,
    }


def run_benchmarks() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the full benchmark suite and return ``(environment, results)``."""
    model_service.clear_model_cache()
    df = load_dataset()
    scaler = model_service.get_scaler()
    preprocessing = model_service.get_preprocessing()
    metrics = model_service.get_metrics()

    MEMORY_SAMPLES.clear()
    baseline_rss = _rss_mb()

    detection = {
        model_id: _benchmark_detection(model_id, df, metrics)
        for model_id in ("pca", "isolation_forest")
    }

    test_df = df[df["split"] == "test"]
    windows_test, _ = build_windows(
        test_df, scaler, preprocessing["window_size"], preprocessing["stride"]
    )
    windows_test = windows_test.astype(np.float32)

    classification: dict[str, Any] = {}
    classification_X: dict[str, np.ndarray] = {}
    for model_id in ("random_forest", "xgboost"):
        result, X_windows = _benchmark_classification(
            model_id, windows_test, scaler.features, metrics
        )
        classification[model_id] = result
        classification_X[model_id] = X_windows

    explanation = {
        model_id: _benchmark_explanation(model_id, classification_X[model_id], metrics)
        for model_id in ("random_forest", "xgboost")
    }

    environment = _environment()
    results: dict[str, Any] = {
        "dataset": {
            "test_rows": int(len(test_df)),
            "test_windows": int(len(X_windows)),
            "detection_batch_rows": int(min(BATCH_ROWS, len(test_df))),
            "single_repetitions": SINGLE_REPETITIONS,
            "shap_single_repetitions": SHAP_SINGLE_REPETITIONS,
        },
        "detection": detection,
        "classification": classification,
        "explanation": explanation,
        "memory": {
            "baseline_rss_mb": float(baseline_rss),
            "peak_rss_mb": float(max(MEMORY_SAMPLES)),
        },
        "targets": {
            "single_p95_ms": SINGLE_P95_TARGET_MS,
            "single_p95_met": bool(
                all(
                    model["single"]["p95_ms"] < SINGLE_P95_TARGET_MS
                    for model in (*detection.values(), *classification.values())
                )
            ),
        },
    }
    return environment, results


def _fmt_bytes(value: int) -> str:
    if value >= 1024 * 1024:
        return f"{value / (1024 * 1024):.2f} MB"
    if value >= 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value} B"


def render_markdown(environment: dict[str, Any], results: dict[str, Any]) -> str:
    """Render benchmark results as a Markdown document."""
    packages = environment["packages"]
    packages_text = ", ".join(f"{name} {version}" for name, version in packages.items())
    lines = [
        "# Benchmarks",
        "",
        f"Generated by `python -m scripts.benchmark` at {environment['generated_at']}.",
        "Every number below is measured on the machine described here and is also stored",
        "in the `benchmarks` table (served by `GET /api/benchmarks/latest`).",
        "",
        "## Environment",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Python | {environment['python']} |",
        f"| Platform | {environment['platform']} |",
        f"| CPU (logical cores) | {environment['cpu_logical']} |",
        f"| Memory | {environment['memory_gb']} GB |",
        f"| Processor | {environment['processor']} |",
        "| Packages | " + packages_text + " |",
        "",
        "## Model size and training time",
        "",
        "| Model | Task | Artifact size | Training time |",
        "|---|---|---|---|",
    ]
    for group in ("detection", "classification"):
        for model in results[group].values():
            lines.append(
                f"| {model['name']} | {model['task']} | {_fmt_bytes(model['artifact_bytes'])} "
                f"| {model['training_seconds']:.2f} s |"
            )

    lines += [
        "",
        "## Single-input inference latency",
        "",
        f"Measured over {results['dataset']['single_repetitions']} repetitions after warm-up.",
        "Detection latency includes feature scaling; classification latency includes",
        "window feature construction.",
        "",
        "| Model | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) |",
        "|---|---|---|---|---|",
    ]
    for group in ("detection", "classification"):
        for model in results[group].values():
            single = model["single"]
            lines.append(
                f"| {model['name']} | {single['p50_ms']:.3f} | {single['p95_ms']:.3f} "
                f"| {single['p99_ms']:.3f} | {single['mean_ms']:.3f} |"
            )

    lines += [
        "",
        "## Batch inference throughput",
        "",
        "| Model | Rows | Best time (s) | Rows/sec | ms/row |",
        "|---|---|---|---|---|",
    ]
    for group in ("detection", "classification"):
        for model in results[group].values():
            batch = model["batch"]
            lines.append(
                f"| {model['name']} | {batch['rows']:,} | {batch['seconds']:.4f} "
                f"| {batch['rows_per_second']:,.0f} | {batch['ms_per_row']:.4f} |"
            )

    lines += [
        "",
        "## Explanation latency (SHAP TreeExplainer)",
        "",
        f"Single-window latency over {results['dataset']['shap_single_repetitions']} repetitions; "
        f"batch latency over {SHAP_BATCH_ROWS} windows.",
        "",
        "| Model | Single p50 (ms) | Single p95 (ms) | Batch ms/row |",
        "|---|---|---|---|",
    ]
    for model in results["explanation"].values():
        single = model["single"]
        lines.append(
            f"| {model['name']} | {single['p50_ms']:.3f} | {single['p95_ms']:.3f} "
            f"| {model['batch']['ms_per_row']:.3f} |"
        )

    memory = results["memory"]
    targets = results["targets"]
    lines += [
        "",
        "## Targets and memory",
        "",
        f"- Single-input inference p95 target: < {targets['single_p95_ms']:.0f} ms — "
        f"**{'met' if targets['single_p95_met'] else 'not met'}**",
        f"- Process RSS: baseline {memory['baseline_rss_mb']:.1f} MB, "
        f"peak {memory['peak_rss_mb']:.1f} MB during the benchmark run",
        f"- Evaluation split: {results['dataset']['test_rows']:,} rows, "
        f"{results['dataset']['test_windows']:,} windows",
        "",
        "> Latency numbers are specific to the machine above. Re-run the script to refresh",
        "> them; do not compare absolute millisecond values across unrelated hardware.",
        "",
    ]
    return "\n".join(lines)


def store_benchmark(environment: dict[str, Any], results: dict[str, Any]) -> int:
    """Persist benchmark results to the database and return the record id."""
    init_db()
    with SessionLocal() as session:
        record = BenchmarkRecord(
            suite="inference",
            environment=environment,
            results=results,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return int(record.id)


def main() -> None:
    configure_logging()
    settings.ensure_directories()
    logger.info("Running benchmarks (this can take a minute)...")
    started = time.perf_counter()
    environment, results = run_benchmarks()
    DOCS_PATH.write_text(render_markdown(environment, results), encoding="utf-8")
    save_json(RESULTS_NAME, {"environment": environment, "results": results})
    record_id = store_benchmark(environment, results)
    logger.info(
        "Benchmarks finished in %.1fs and stored as benchmark #%d",
        time.perf_counter() - started,
        record_id,
    )
    print(render_markdown(environment, results))


if __name__ == "__main__":
    main()
