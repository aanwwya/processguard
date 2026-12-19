"""Random Forest fault classifier."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .classification import FaultClassifier


def fit_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    seed: int = 42,
    n_estimators: int = 300,
    unknown_threshold: float = 0.5,
) -> FaultClassifier:
    """Train a class-balanced Random Forest on window features.

    Training uses all cores, but the fitted model is pinned to one job for
    inference because thread-pool overhead dominates single-row prediction.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X, y)
    model.n_jobs = 1
    return FaultClassifier(
        model=model,
        feature_names=list(feature_names),
        classes=[int(c) for c in model.classes_],
        model_type="random_forest",
        unknown_threshold=unknown_threshold,
    )
