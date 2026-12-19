"""Tests for the PCA monitoring model."""

from __future__ import annotations

import numpy as np

from app.ml.pca_monitor import PCAMonitor


def test_pca_scores_and_detects_shifted_data() -> None:
    rng = np.random.default_rng(0)
    normal_train = rng.normal(0.0, 1.0, (300, 10))
    normal_val = rng.normal(0.0, 1.0, (100, 10))
    shifted = rng.normal(0.0, 1.0, (100, 10)) + 3.0
    names = [f"sensor_{i}" for i in range(10)]

    monitor = PCAMonitor.fit(
        normal_train, normal_val, names, variance_ratio=0.8, threshold_quantile=0.99
    )

    t2, spe = monitor.score(normal_val)
    assert t2.shape == (100,)
    assert np.all(spe >= 0.0)

    assert monitor.predict(normal_val).mean() <= 0.05
    assert monitor.predict(shifted).mean() > 0.5
    assert monitor.anomaly_score(shifted).mean() > monitor.anomaly_score(normal_val).mean()
    assert monitor.feature_names == names
    assert monitor.t2_threshold > 0.0
    assert monitor.spe_threshold > 0.0
