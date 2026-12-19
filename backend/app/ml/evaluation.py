"""Evaluation metrics for detection, classification, and root-cause attribution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

KS: tuple[int, ...] = (1, 3, 5)


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Return precision/recall/F1/FPR/FNR and optional ranking metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    true_positives = int(np.sum((y_true == 1) & (y_pred == 1)))
    false_positives = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_negatives = int(np.sum((y_true == 1) & (y_pred == 0)))
    true_negatives = int(np.sum((y_true == 0) & (y_pred == 0)))

    metrics: dict[str, float] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": false_positives / max(1, false_positives + true_negatives),
        "false_negative_rate": false_negatives / max(1, false_negatives + true_positives),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
    }

    if scores is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    return metrics


def sweep_thresholds(
    scores: np.ndarray,
    y_true: np.ndarray,
    quantiles: Sequence[float] = (0.80, 0.90, 0.95, 0.99, 0.995, 0.999),
) -> list[dict[str, float]]:
    """Evaluate detection at thresholds drawn from score quantiles."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(int)
    rows: list[dict[str, float]] = []
    for quantile in quantiles:
        threshold = float(np.quantile(scores, quantile))
        predictions = (scores > threshold).astype(int)
        metrics = binary_metrics(y_true, predictions, scores)
        rows.append(
            {
                "quantile": float(quantile),
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
            }
        )
    return rows


def per_fault_detection_rate(
    fault_ids: np.ndarray,
    flags: np.ndarray,
    fault_names: dict[int, str] | None = None,
) -> dict[str, float]:
    """Recall per fault id among faulty rows/windows (excludes id 0)."""
    fault_ids = np.asarray(fault_ids).astype(int)
    flags = np.asarray(flags).astype(int)
    rates: dict[str, float] = {}
    for fault_id in sorted(set(fault_ids.tolist())):
        if fault_id == 0:
            continue
        mask = fault_ids == fault_id
        rate = float(np.mean(flags[mask])) if np.any(mask) else 0.0
        name = fault_names.get(fault_id, str(fault_id)) if fault_names else str(fault_id)
        rates[name] = rate
    return rates


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[int],
    *,
    unknown_label: int = -1,
) -> dict[str, Any]:
    """Evaluate a multi-class fault classifier (unknown predicted as -1)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = [int(c) for c in classes]

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_c, recall_c, f1_c, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    unknown_rate = float(np.mean(y_pred == unknown_label))

    per_class = {
        str(label): {
            "precision": float(precision_c[index]),
            "recall": float(recall_c[index]),
            "f1": float(f1_c[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }

    pairs: list[tuple[int, int, int]] = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and matrix[i, j] > 0:
                pairs.append((int(true_label), int(pred_label), int(matrix[i, j])))
    pairs.sort(key=lambda item: item[2], reverse=True)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "unknown_rate": unknown_rate,
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "confused_pairs": [
            {"true": true_label, "predicted": pred_label, "count": count}
            for true_label, pred_label, count in pairs[:10]
        ],
    }


def macro_ranking_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: Sequence[int],
) -> dict[str, float | None]:
    """Return one-vs-rest macro ROC-AUC and PR-AUC for a multi-class classifier."""
    labels = [int(c) for c in classes]
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=np.float64)

    roc_auc: float | None
    try:
        roc_auc = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels)
        )
    except ValueError:
        roc_auc = None

    pr_aucs: list[float] = []
    for index, label in enumerate(labels):
        positives = (y_true == label).astype(int)
        if positives.sum() > 0:
            pr_aucs.append(float(average_precision_score(positives, y_proba[:, index])))
    return {
        "roc_auc_macro_ovr": roc_auc,
        "pr_auc_macro_ovr": float(np.mean(pr_aucs)) if pr_aucs else None,
    }


def rca_metrics(
    ranked_sensors: Sequence[Sequence[str]],
    cause_sensors: Sequence[Sequence[str]],
    ks: Sequence[int] = KS,
) -> dict[str, Any]:
    """Score root-cause rankings against known cause sensors.

    ``ranked_sensors[i]`` is a list of sensor names ordered most-contributing first;
    ``cause_sensors[i]`` is the ground-truth list for the same case.
    """
    n_cases = len(ranked_sensors)
    hit_counts = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []

    for ranking, causes in zip(ranked_sensors, cause_sensors, strict=True):
        cause_set = set(causes)
        if not cause_set or not ranking:
            reciprocal_ranks.append(0.0)
            continue
        first_rank: int | None = None
        for position, sensor in enumerate(ranking, start=1):
            if sensor in cause_set:
                first_rank = position
                break
        if first_rank is None:
            reciprocal_ranks.append(0.0)
            continue
        reciprocal_ranks.append(1.0 / first_rank)
        for k in ks:
            if first_rank <= k:
                hit_counts[k] += 1

    return {
        "cases": n_cases,
        "top_k_hit_rate": {str(k): hit_counts[k] / max(1, n_cases) for k in ks},
        "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
    }
