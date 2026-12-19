"""Tests for supervised fault classifiers and classification metrics."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.evaluation import classification_metrics
from app.ml.random_forest import fit_random_forest
from app.ml.xgboost_model import fit_xgboost


def _separable_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(3)
    blocks = [rng.normal(center, 0.3, (60, 4)) for center in (0.0, 2.0, 4.0)]
    X = np.vstack(blocks)
    y = np.array([0] * 60 + [1] * 60 + [2] * 60)
    names = [f"feature_{i}" for i in range(4)]
    return X, y, names


@pytest.mark.parametrize("trainer", [fit_random_forest, fit_xgboost])
def test_classifier_fits_and_predicts(trainer) -> None:  # type: ignore[no-untyped-def]
    X, y, names = _separable_data()
    if trainer is fit_random_forest:
        classifier = trainer(X, y, names, n_estimators=30, seed=0)
    else:
        classifier = trainer(X, y, names, n_estimators=30, seed=0)

    probabilities = classifier.predict_proba(X)
    assert probabilities.shape == (len(X), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    labels, best_probability = classifier.predict(X)
    assert set(labels.tolist()) <= {0, 1, 2}
    assert np.mean(labels == y) > 0.95
    assert np.all((best_probability >= 0.0) & (best_probability <= 1.0))

    metrics = classification_metrics(y, labels, [0, 1, 2])
    assert metrics["accuracy"] > 0.95
    assert len(metrics["confusion_matrix"]) == 3
    assert metrics["unknown_rate"] == 0.0


def test_unknown_handling() -> None:
    X, y, names = _separable_data()
    classifier = fit_random_forest(X, y, names, n_estimators=30, seed=0)
    classifier.unknown_threshold = 1.01
    labels, _ = classifier.predict(X[:10])
    assert np.all(labels == -1)

    metrics = classification_metrics(y[:10], labels, [0, 1, 2])
    assert metrics["unknown_rate"] == 1.0
