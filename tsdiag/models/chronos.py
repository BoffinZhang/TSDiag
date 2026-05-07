"""Chronos zero-shot adapter for TSDiag.

Chronos is a TSFM (Time Series Foundation Model) that requires no training.
This adapter wraps the HuggingFace chronos-forecasting package to expose
the standard ForecastModel interface.

Since Chronos is zero-shot, ``fit()`` is a no-op.  The model uses the
``ChronosPipeline`` to predict the median of the predictive distribution.

Requires: ``pip install chronos-forecasting``
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from tsdiag.models.base import ForecastModel


class ChronosModel(ForecastModel):
    """Zero-shot Chronos wrapper.

    Parameters
    ----------
    horizon : int
    model_size : str
        One of ``'tiny'``, ``'mini'``, ``'small'``, ``'base'``, ``'large'``.
        Defaults to ``'tiny'`` for fast pilot experiments.
    device_map : str
        ``'cuda'``, ``'cpu'``, or ``'auto'``.
    num_samples : int
        Number of Monte Carlo samples for the predictive distribution.
    batch_size : int
        Inference batch size.
    """

    name = "Chronos"

    def __init__(
        self,
        horizon: int,
        model_size: str = "tiny",
        device_map: str = "auto",
        num_samples: int = 20,
        batch_size: int = 64,
    ):
        self.horizon = horizon
        self.model_size = model_size
        self.device_map = device_map
        self.num_samples = num_samples
        self.batch_size = batch_size
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return
        try:
            import torch
            from chronos import ChronosPipeline
        except ImportError as e:
            raise ImportError(
                "chronos-forecasting is required. pip install chronos-forecasting"
            ) from e

        dtype = torch.bfloat16 if self.device_map != "cpu" else torch.float32
        self._pipeline = ChronosPipeline.from_pretrained(
            f"amazon/chronos-t5-{self.model_size}",
            device_map=self.device_map,
            dtype=dtype,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "ChronosModel":
        """No-op: Chronos is zero-shot."""
        self._load()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run zero-shot Chronos inference.

        Parameters
        ----------
        X : np.ndarray, shape (N, context_len, C)

        Returns
        -------
        np.ndarray, shape (N, horizon, C)
        """
        self._load()
        import torch

        N, context_len, C = X.shape
        all_preds = np.empty((N, self.horizon, C))

        for c in range(C):
            # Process in batches to avoid OOM
            ctx_c = X[:, :, c]  # (N, context_len)
            preds_c = np.empty((N, self.horizon))

            for start in range(0, N, self.batch_size):
                end = min(start + self.batch_size, N)
                batch = ctx_c[start:end]  # (B, context_len)

                # Convert to list of tensors (Chronos API)
                context_list = [
                    torch.tensor(batch[i], dtype=torch.float32)
                    for i in range(len(batch))
                ]

                # Chronos 2.x returns (B, num_samples, horizon)
                forecast = self._pipeline.predict(
                    context_list,
                    prediction_length=self.horizon,
                    num_samples=self.num_samples,
                )
                # Take median over samples axis (axis=1 for 2.x shape)
                forecast_np = forecast.float().numpy()  # (B, num_samples, horizon)
                if forecast_np.ndim == 3:
                    median = np.median(forecast_np, axis=1)  # (B, horizon)
                else:
                    # fallback for older (num_samples, B, horizon) format
                    median = np.median(forecast_np, axis=0)  # (B, horizon)
                preds_c[start:end] = median

            all_preds[:, :, c] = preds_c

        return all_preds
