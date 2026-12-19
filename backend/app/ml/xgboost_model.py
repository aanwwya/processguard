"""XGBoost fault classifier."""

from __future__ import annotations

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .classification import FaultClassifier


def fit_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    seed: int = 42,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    unknown_threshold: float = 0.5,
) -> FaultClassifier:
    """Train a class-balanced XGBoost multi-class classifier on window features."""
    classes = np.unique(y)
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(classes),
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )
    sample_weight = compute_sample_weight("balanced", y)
    model.fit(X, y, sample_weight=sample_weight)
    return FaultClassifier(
        model=model,
        feature_names=list(feature_names),
        classes=[int(c) for c in model.classes_],
        model_type="xgboost",
        unknown_threshold=unknown_threshold,
    )
