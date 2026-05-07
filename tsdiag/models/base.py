"""Base class for forecast model adapters."""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class ForecastModel(ABC):
    """Unified interface for time-series forecasting models.

    All models expose a fit/predict interface over numpy arrays with
    shape convention ``(n, T, C)``.
    """

    name: str = "ForecastModel"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "ForecastModel":
        """Fit model on training data.

        Parameters
        ----------
        X : np.ndarray, shape (N, context_len, C)
            Context windows.
        y : np.ndarray, shape (N, horizon, C)
            Target forecasts.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        self
        """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict future values.

        Parameters
        ----------
        X : np.ndarray, shape (N, context_len, C)
            Context windows.

        Returns
        -------
        np.ndarray, shape (N, horizon, C)
        """

    def mse(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """Compute MSE on given context+target pairs."""
        y_hat = self.predict(X)
        return float(np.mean((y_hat - y_true) ** 2))
