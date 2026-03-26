"""Ensemble model combining multiple prediction strategies."""

import numpy as np
from typing import Optional
from .model import StockPredictor


class EnsemblePredictor:
    """Combine predictions from multiple models for improved accuracy."""

    def __init__(self, models: list[StockPredictor] | None = None):
        self.models = models or []
        self.weights: list[float] = []

    def add_model(self, model: StockPredictor, weight: float = 1.0) -> None:
        self.models.append(model)
        self.weights.append(weight)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Weighted average prediction from all models."""
        if not self.models:
            raise RuntimeError("No models in ensemble")

        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)

        weights = np.array(self.weights) / sum(self.weights)
        weighted = np.average(predictions, axis=0, weights=weights)
        return weighted

    def evaluate_ensemble(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        """Evaluate ensemble performance."""
        y_pred = self.predict(X)
        return self.models[0].evaluate(y_true, y_pred) if self.models else {}
