"""Shared wrapper for supervised fault classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

UNKNOWN_LABEL = -1


@dataclass
class FaultClassifier:
    """Wraps a fitted scikit-learn style classifier with uncertainty handling."""

    model: Any
    feature_names: list[str]
    classes: list[int]
    model_type: str
    unknown_threshold: float = 0.5

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities with columns aligned to ``self.classes``."""
        return np.asarray(self.model.predict_proba(X), dtype=np.float64)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(labels, best_probability)``.

        Predictions whose best probability is below ``unknown_threshold`` are
        relabelled as :data:`UNKNOWN_LABEL`.
        """
        probabilities = self.predict_proba(X)
        best_index = probabilities.argmax(axis=1)
        best_probability = probabilities[np.arange(len(probabilities)), best_index]
        class_array = np.asarray(self.classes)
        labels = class_array[best_index]
        labels = np.where(best_probability < self.unknown_threshold, UNKNOWN_LABEL, labels)
        return labels.astype(int), best_probability

    def feature_importances(self) -> np.ndarray | None:
        """Return model feature importances when the estimator exposes them."""
        importances = getattr(self.model, "feature_importances_", None)
        return None if importances is None else np.asarray(importances, dtype=np.float64)

    def probability_by_class(self, probabilities_row: np.ndarray) -> dict[int, float]:
        """Map a single probability row to ``{class_id: probability}``."""
        return {
            int(class_id): float(probability)
            for class_id, probability in zip(self.classes, probabilities_row, strict=True)
        }
