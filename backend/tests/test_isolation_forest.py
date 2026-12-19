"""Tests for the Isolation Forest monitor."""

from __future__ import annotations

import numpy as np

from app.ml.isolation_forest import IsolationForestMonitor


def test_isolation_forest_scores_and_flags_shifted_data() -> None:
    rng = np.random.default_rng(1)
    normal_train = rng.normal(0.0, 1.0, (300, 5))
    normal_val = rng.normal(0.0, 1.0, (100, 5))
    shifted = rng.normal(0.0, 1.0, (100, 5)) + 5.0
    names = [f"sensor_{i}" for i in range(5)]

    monitor = IsolationForestMonitor.fit(
        normal_train,
        normal_val,
        names,
        n_estimators=50,
        seed=0,
        threshold_quantile=0.99,
    )

    assert monitor.score(normal_val).shape == (100,)
    assert monitor.predict(normal_val).mean() <= 0.05
    assert monitor.predict(shifted).mean() > 0.5
    assert monitor.score(shifted).mean() > monitor.score(normal_val).mean()
