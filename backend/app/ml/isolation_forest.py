"""Isolation Forest anomaly detection fitted on normal operating data.

The forest is fitted in a PCA-whitened subspace of the normal data by default.
Correlated industrial sensors make raw-feature isolation less sensitive; projecting
onto principal components first gives the forest a fairer chance. Set
``projection_variance_ratio=None`` to fit on raw scaled sensors instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


@dataclass
class IsolationForestMonitor:
    """Fitted Isolation Forest with an empirically calibrated threshold."""

    model: IsolationForest
    feature_names: list[str]
    threshold: float
    projection_mean: np.ndarray | None = None
    projection_components: np.ndarray | None = None

    def _project(self, X: np.ndarray) -> np.ndarray:
        data = np.asarray(X, dtype=np.float64)
        if self.projection_components is not None and self.projection_mean is not None:
            return (data - self.projection_mean) @ self.projection_components.T
        return data

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        X_val: np.ndarray,
        feature_names: list[str],
        *,
        n_estimators: int = 200,
        seed: int = 42,
        threshold_quantile: float = 0.99,
        projection_variance_ratio: float | None = 0.90,
    ) -> IsolationForestMonitor:
        """Fit on normal training data and calibrate the threshold on validation."""
        train_features = np.asarray(X_train, dtype=np.float64)
        projection_mean: np.ndarray | None = None
        projection_components: np.ndarray | None = None

        if projection_variance_ratio is not None:
            projection = PCA(
                n_components=projection_variance_ratio, svd_solver="full"
            ).fit(X_train)
            projection_mean = projection.mean_
            projection_components = projection.components_
            train_features = (X_train - projection_mean) @ projection_components.T

        model = IsolationForest(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        ).fit(train_features)
        monitor = cls(
            model=model,
            feature_names=list(feature_names),
            threshold=0.0,
            projection_mean=projection_mean,
            projection_components=projection_components,
        )
        val_scores = monitor.score(X_val)
        monitor.threshold = float(np.quantile(val_scores, threshold_quantile))
        return monitor

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return an anomaly score per row (higher = more anomalous)."""
        return -self.model.decision_function(self._project(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return a boolean anomaly flag per row (True = abnormal)."""
        return self.score(X) > self.threshold
