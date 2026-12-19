"""Train all ProcessGuard models, evaluate them, and persist artifacts.

Usage::

    python -m scripts.train_all
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.ml.evaluation import (
    binary_metrics,
    classification_metrics,
    macro_ranking_metrics,
    per_fault_detection_rate,
    rca_metrics,
    sweep_thresholds,
)
from app.ml.explainability import (
    make_tree_explainer,
    rank_sensors_from_feature_contributions,
    shap_values_for_classifier,
)
from app.ml.isolation_forest import IsolationForestMonitor
from app.ml.pca_monitor import PCAMonitor
from app.ml.random_forest import fit_random_forest
from app.ml.registry import (
    ISOLATION_FOREST_ARTIFACT,
    METRICS_JSON,
    PCA_ARTIFACT,
    PREPROCESSING_JSON,
    RANDOM_FOREST_ARTIFACT,
    REGISTRY_JSON,
    XGBOOST_ARTIFACT,
    artifact_path,
    save_artifact,
    save_json,
    utc_now_iso,
)
from app.ml.xgboost_model import fit_xgboost
from app.services.data_loader import load_dataset, sensor_columns
from app.services.preprocessing import (
    ScalerState,
    build_windows,
    fit_scaler,
    save_config,
    transform_features,
    window_feature_matrix,
)
from app.simulator.spec import FAULTS, NORMAL_FAULT_ID, NORMAL_FAULT_NAME

RCA_SAMPLE_SIZE = 100
PCA_VARIANCE_RATIO = 0.90
BENCHMARK_QUANTILES = (0.30, 0.50, 0.70, 0.90, 0.95, 0.99, 0.995, 0.999)


def _fault_name_map() -> dict[int, str]:
    names = {NORMAL_FAULT_ID: NORMAL_FAULT_NAME}
    names.update({fault.id: fault.name for fault in FAULTS})
    return names


def _evaluate_detection_point(
    flags: np.ndarray,
    scores: np.ndarray,
    df: pd.DataFrame,
    fault_names: dict[int, str],
) -> dict[str, Any]:
    """Evaluate sample-level detection on the test split."""
    in_scope = (
        (df["split"] == "test") & ((df["fault_id"] == 0) | (df["time_offset"] >= 0))
    ).to_numpy()
    y_true = (df.loc[in_scope, "fault_id"].to_numpy() != 0).astype(int)
    y_pred = flags[in_scope].astype(int)
    result: dict[str, Any] = {
        "metrics": binary_metrics(y_true, y_pred, scores[in_scope]),
        "threshold_sweep": sweep_thresholds(scores[in_scope], y_true, BENCHMARK_QUANTILES),
    }
    faulty = in_scope & (df["fault_id"].to_numpy() != 0)
    result["per_fault_detection_rate"] = per_fault_detection_rate(
        df.loc[faulty, "fault_id"].to_numpy(), flags[faulty], fault_names
    )
    return result


def _evaluate_detection_window(
    flags: np.ndarray,
    scores: np.ndarray,
    meta: pd.DataFrame,
    fault_names: dict[int, str],
) -> dict[str, Any]:
    """Evaluate window-level detection on the test split."""
    in_scope = (
        (meta["split"] == "test")
        & ((meta["fault_id"] == 0) | (meta["min_time_offset"] >= 0))
    ).to_numpy()
    y_true = (meta.loc[in_scope, "fault_id"].to_numpy() != 0).astype(int)
    y_pred = flags[in_scope].astype(int)
    result: dict[str, Any] = {
        "metrics": binary_metrics(y_true, y_pred, scores[in_scope]),
    }
    faulty = in_scope & (meta["fault_id"].to_numpy() != 0)
    result["per_fault_detection_rate"] = per_fault_detection_rate(
        meta.loc[faulty, "fault_id"].to_numpy(), flags[faulty], fault_names
    )
    return result


def _evaluate_anomaly_model(
    monitor: Any,
    score_fn: Callable[[np.ndarray], np.ndarray],
    windows: np.ndarray,
    meta: pd.DataFrame,
    df: pd.DataFrame,
    scaler: ScalerState,
    fault_names: dict[int, str],
    threshold_quantile: float,
) -> dict[str, Any]:
    """Evaluate an anomaly model at point and window level.

    Point thresholds are stored on the monitor. Window thresholds are calibrated
    separately on normal validation windows so that window-level false-alarm rates
    stay near the target instead of being inflated by "any sample in the window".
    """
    X_all = transform_features(df, scaler)
    point_flags = monitor.predict(X_all)
    point_scores = score_fn(X_all)

    n_windows, window_size, n_features = windows.shape
    flat_windows = windows.reshape(-1, n_features)
    window_scores = score_fn(flat_windows).reshape(n_windows, window_size).max(axis=1)

    val_normal_windows = (
        (meta["split"] == "val") & (meta["fault_id"] == 0)
    ).to_numpy()
    window_threshold = float(
        np.quantile(window_scores[val_normal_windows], threshold_quantile)
    )
    window_flags = window_scores > window_threshold

    window_result = _evaluate_detection_window(
        window_flags, window_scores, meta, fault_names
    )
    window_result["threshold"] = window_threshold

    return {
        "point": _evaluate_detection_point(point_flags, point_scores, df, fault_names),
        "window": window_result,
    }


def _sensor_importance_ranking(classifier: Any, feature_names: list[str]) -> list[str]:
    importances = classifier.feature_importances()
    if importances is None:
        return []
    ranked = rank_sensors_from_feature_contributions(importances, feature_names)
    return [sensor for sensor, _ in ranked]


def _evaluate_rca(
    meta: pd.DataFrame,
    windows: np.ndarray,
    scaler: ScalerState,
    feature_names: list[str],
    classifiers: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Evaluate root-cause attribution against ground-truth cause sensors."""
    faulty_test = (
        (meta["split"] == "test")
        & (meta["fault_id"].to_numpy() != 0)
        & (meta["min_time_offset"].to_numpy() >= 0)
    )
    candidate_indices = np.where(faulty_test)[0]
    rng = np.random.default_rng(seed)
    if len(candidate_indices) > RCA_SAMPLE_SIZE:
        indices = np.sort(rng.choice(candidate_indices, RCA_SAMPLE_SIZE, replace=False))
    else:
        indices = candidate_indices

    cause_lists = [
        [name for name in str(text).split(";") if name]
        for text in meta.loc[indices, "cause_sensors"]
    ]

    deviation_rankings: list[list[str]] = []
    for index in indices:
        mean_z = windows[index].mean(axis=0)
        order = np.argsort(-np.abs(mean_z))
        deviation_rankings.append([scaler.features[i] for i in order])

    results: dict[str, Any] = {
        "cases": int(len(indices)),
        "deviation": rca_metrics(deviation_rankings, cause_lists),
    }

    X_rca = window_feature_matrix(windows[indices], scaler.features)[0]
    for model_name, classifier in classifiers.items():
        importance_ranking = _sensor_importance_ranking(classifier, feature_names)
        if importance_ranking:
            results[f"{model_name}_importance"] = rca_metrics(
                [importance_ranking] * len(indices), cause_lists
            )

        explainer = make_tree_explainer(classifier.model)
        shap_matrix = shap_values_for_classifier(classifier, X_rca, explainer)
        rankings = [
            [
                sensor
                for sensor, _ in rank_sensors_from_feature_contributions(row, feature_names)
            ]
            for row in shap_matrix
        ]
        results[f"{model_name}_shap"] = rca_metrics(rankings, cause_lists)
    return results


def train_all() -> dict[str, Any]:
    """Train, evaluate, and persist all models. Returns the registry payload."""
    started = time.perf_counter()
    df = load_dataset()
    fault_names = _fault_name_map()

    preprocessing_started = time.perf_counter()
    scaler = fit_scaler(df, sensor_columns(df))
    save_config(
        artifact_path(PREPROCESSING_JSON),
        scaler,
        window_size=settings.window_size,
        stride=settings.window_stride,
        onset=settings.fault_onset,
    )
    windows, meta = build_windows(df, scaler, settings.window_size, settings.window_stride)
    preprocessing_seconds = time.perf_counter() - preprocessing_started

    X_all = transform_features(df, scaler)
    train_normal = ((df["split"] == "train") & (df["fault_id"] == 0)).to_numpy()
    val_normal = ((df["split"] == "val") & (df["fault_id"] == 0)).to_numpy()

    # --- Anomaly detection models ---
    pca_started = time.perf_counter()
    pca = PCAMonitor.fit(
        X_all[train_normal],
        X_all[val_normal],
        scaler.features,
        variance_ratio=PCA_VARIANCE_RATIO,
        threshold_quantile=settings.anomaly_threshold_quantile,
    )
    pca_seconds = time.perf_counter() - pca_started
    pca_metrics = _evaluate_anomaly_model(
        pca,
        pca.anomaly_score,
        windows,
        meta,
        df,
        scaler,
        fault_names,
        settings.anomaly_threshold_quantile,
    )
    pca_metrics["thresholds"] = {
        "t2": pca.t2_threshold,
        "spe": pca.spe_threshold,
        "quantile": settings.anomaly_threshold_quantile,
    }
    pca_metrics["n_components"] = int(pca.components.shape[0])

    forest_started = time.perf_counter()
    forest = IsolationForestMonitor.fit(
        X_all[train_normal],
        X_all[val_normal],
        scaler.features,
        seed=settings.simulator_seed,
        threshold_quantile=settings.anomaly_threshold_quantile,
    )
    forest_seconds = time.perf_counter() - forest_started
    forest_metrics = _evaluate_anomaly_model(
        forest,
        forest.score,
        windows,
        meta,
        df,
        scaler,
        fault_names,
        settings.anomaly_threshold_quantile,
    )
    forest_metrics["threshold"] = forest.threshold

    # --- Supervised fault classification ---
    X_window, feature_names = window_feature_matrix(windows, scaler.features)
    labels = meta["fault_id"].to_numpy()
    eligible = (
        (meta["fault_id"] == 0) | (meta["min_time_offset"] >= 0)
    ).to_numpy()
    train_mask = ((meta["split"] == "train").to_numpy()) & eligible
    test_mask = ((meta["split"] == "test").to_numpy()) & eligible

    X_train, y_train = X_window[train_mask], labels[train_mask]
    X_test, y_test = X_window[test_mask], labels[test_mask]
    classes = sorted(int(value) for value in np.unique(labels))

    rf_started = time.perf_counter()
    random_forest = fit_random_forest(
        X_train,
        y_train,
        feature_names,
        seed=settings.simulator_seed,
        unknown_threshold=settings.unknown_probability_threshold,
    )
    rf_seconds = time.perf_counter() - rf_started

    xgb_started = time.perf_counter()
    xgboost = fit_xgboost(
        X_train,
        y_train,
        feature_names,
        seed=settings.simulator_seed,
        unknown_threshold=settings.unknown_probability_threshold,
    )
    xgb_seconds = time.perf_counter() - xgb_started

    classifier_metrics: dict[str, Any] = {}
    for name, classifier in (("random_forest", random_forest), ("xgboost", xgboost)):
        predicted, _ = classifier.predict(X_test)
        probabilities = classifier.predict_proba(X_test)
        metrics = classification_metrics(y_test, predicted, classes)
        metrics["ranking"] = macro_ranking_metrics(y_test, probabilities, classes)
        classifier_metrics[name] = metrics

    rca_started = time.perf_counter()
    rca = _evaluate_rca(
        meta,
        windows,
        scaler,
        feature_names,
        {"random_forest": random_forest, "xgboost": xgboost},
        settings.simulator_seed,
    )
    rca_seconds = time.perf_counter() - rca_started

    # --- Persist artifacts ---
    artifact_sizes = {
        "pca": save_artifact(PCA_ARTIFACT, pca),
        "isolation_forest": save_artifact(ISOLATION_FOREST_ARTIFACT, forest),
        "random_forest": save_artifact(RANDOM_FOREST_ARTIFACT, random_forest),
        "xgboost": save_artifact(XGBOOST_ARTIFACT, xgboost),
    }

    dataset_info = {
        "rows": int(len(df)),
        "runs": int(df["run_id"].nunique()),
        "sensors": len(scaler.features),
        "features": len(feature_names),
        "window_size": settings.window_size,
        "window_stride": settings.window_stride,
        "fault_onset": settings.fault_onset,
        "train_windows": int(train_mask.sum()),
        "test_windows": int(test_mask.sum()),
        "preprocessing_seconds": preprocessing_seconds,
    }

    metrics_payload: dict[str, Any] = {
        "dataset": dataset_info,
        "pca": pca_metrics,
        "isolation_forest": forest_metrics,
        "random_forest": classifier_metrics["random_forest"],
        "xgboost": classifier_metrics["xgboost"],
        "rca": rca,
        "timings": {
            "preprocessing_seconds": preprocessing_seconds,
            "pca_fit_seconds": pca_seconds,
            "isolation_forest_fit_seconds": forest_seconds,
            "random_forest_fit_seconds": rf_seconds,
            "xgboost_fit_seconds": xgb_seconds,
            "rca_evaluation_seconds": rca_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }
    save_json(METRICS_JSON, metrics_payload)

    def _summary_detection(model_metrics: dict[str, Any]) -> dict[str, float]:
        window_metrics = model_metrics["window"]["metrics"]
        return {
            "precision": window_metrics["precision"],
            "recall": window_metrics["recall"],
            "f1": window_metrics["f1"],
            "false_positive_rate": window_metrics["false_positive_rate"],
        }

    def _summary_classification(model_metrics: dict[str, Any]) -> dict[str, float]:
        ranking = model_metrics.get("ranking", {})
        return {
            "accuracy": model_metrics["accuracy"],
            "macro_f1": model_metrics["macro_f1"],
            "macro_precision": model_metrics["macro_precision"],
            "macro_recall": model_metrics["macro_recall"],
            "roc_auc_macro_ovr": float(ranking.get("roc_auc_macro_ovr") or 0.0),
            "pr_auc_macro_ovr": float(ranking.get("pr_auc_macro_ovr") or 0.0),
        }

    registry_payload: dict[str, Any] = {
        "trained_at": utc_now_iso(),
        "dataset": dataset_info,
        "models": {
            "pca": {
                "id": "pca",
                "name": "PCA T²/SPE Monitor",
                "task": "anomaly_detection",
                "version": "1",
                "artifact": PCA_ARTIFACT,
                "artifact_bytes": artifact_sizes["pca"],
                "training_seconds": pca_seconds,
                "summary_metrics": _summary_detection(pca_metrics),
            },
            "isolation_forest": {
                "id": "isolation_forest",
                "name": "Isolation Forest",
                "task": "anomaly_detection",
                "version": "1",
                "artifact": ISOLATION_FOREST_ARTIFACT,
                "artifact_bytes": artifact_sizes["isolation_forest"],
                "training_seconds": forest_seconds,
                "summary_metrics": _summary_detection(forest_metrics),
            },
            "random_forest": {
                "id": "random_forest",
                "name": "Random Forest Classifier",
                "task": "fault_classification",
                "version": "1",
                "artifact": RANDOM_FOREST_ARTIFACT,
                "artifact_bytes": artifact_sizes["random_forest"],
                "training_seconds": rf_seconds,
                "summary_metrics": _summary_classification(classifier_metrics["random_forest"]),
            },
            "xgboost": {
                "id": "xgboost",
                "name": "XGBoost Classifier",
                "task": "fault_classification",
                "version": "1",
                "artifact": XGBOOST_ARTIFACT,
                "artifact_bytes": artifact_sizes["xgboost"],
                "training_seconds": xgb_seconds,
                "summary_metrics": _summary_classification(classifier_metrics["xgboost"]),
            },
        },
    }
    save_json(REGISTRY_JSON, registry_payload)
    return registry_payload


def main() -> None:
    registry = train_all()
    print(f"Trained {len(registry['models'])} models at {registry['trained_at']}")
    for model_id, model in registry["models"].items():
        print(f"  {model_id:18s} {model['summary_metrics']}")


if __name__ == "__main__":
    main()
