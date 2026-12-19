"""PCA-based statistical process monitoring (Hotelling's T² and SPE/Q).

The monitor is fitted on normal training data. Thresholds are calibrated on normal
validation data at a configurable quantile (default 99th percentile).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class PCAMonitor:
    """Fitted PCA monitor with T² and SPE thresholds."""

    mean: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    feature_names: list[str]
    t2_threshold: float = 0.0
    spe_threshold: float = 0.0

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        X_val: np.ndarray,
        feature_names: list[str],
        *,
        variance_ratio: float = 0.90,
        threshold_quantile: float = 0.99,
    ) -> PCAMonitor:
        """Fit PCA on normal training data and calibrate thresholds on validation."""
        pca = PCA(n_components=variance_ratio, svd_solver="full").fit(X_train)
        monitor = cls(
            mean=pca.mean_,
            components=pca.components_,
            explained_variance=pca.explained_variance_,
            explained_variance_ratio=pca.explained_variance_ratio_,
            feature_names=list(feature_names),
        )
        t2_val, spe_val = monitor.score(X_val)
        monitor.t2_threshold = float(np.quantile(t2_val, threshold_quantile))
        monitor.spe_threshold = float(np.quantile(spe_val, threshold_quantile))
        return monitor

    def score(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(t2, spe)`` for each row of ``X``."""
        data = np.asarray(X, dtype=np.float64)
        centered = data - self.mean
        projections = centered @ self.components.T
        t2 = np.sum(projections**2 / self.explained_variance, axis=1)
        reconstructed = projections @ self.components + self.mean
        residual = data - reconstructed
        spe = np.sum(residual**2, axis=1)
        return t2, spe

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return a boolean anomaly flag per row (True = abnormal)."""
        t2, spe = self.score(X)
        return (t2 > self.t2_threshold) | (spe > self.spe_threshold)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return a scalar anomaly score: the larger of T²/threshold and SPE/threshold."""
        t2, spe = self.score(X)
        return np.maximum(
            t2 / max(self.t2_threshold, 1e-12),
            spe / max(self.spe_threshold, 1e-12),
        )
