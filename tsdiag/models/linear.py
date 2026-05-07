"""Linear baseline models: DLinear and ordinary linear regression."""
from __future__ import annotations

from typing import Optional
import numpy as np

from tsdiag.models.base import ForecastModel

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


class LinearRegressionModel(ForecastModel):
    """Per-step multivariate linear regression baseline.

    For each horizon step h, fits a separate linear model mapping the
    flattened context window to y[:, h, :].  At prediction time each
    step is forecast independently.

    This is the simplest learnable model and serves as a sanity check:
    on AR(1) data the approximation error should be near zero.
    """

    name = "LinearRegression"

    def __init__(self, horizon: int):
        self.horizon = horizon
        self._coefs: list[np.ndarray] = []   # one (context_len*C, C) per step
        self._intercepts: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "LinearRegressionModel":
        N, context_len, C = X.shape
        X_flat = X.reshape(N, context_len * C)  # (N, context_len*C)
        self._coefs = []
        self._intercepts = []
        for h in range(self.horizon):
            y_h = y[:, h, :]  # (N, C)
            # Least-squares: (X^T X)^{-1} X^T y  — one solve per output dim
            coef = np.linalg.lstsq(
                np.column_stack([X_flat, np.ones(N)]),
                y_h,
                rcond=None,
            )[0]
            self._coefs.append(coef[:-1])       # (context_len*C, C)
            self._intercepts.append(coef[-1])   # (C,)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        N, context_len, C = X.shape
        X_flat = X.reshape(N, context_len * C)
        preds = np.stack(
            [X_flat @ self._coefs[h] + self._intercepts[h] for h in range(self.horizon)],
            axis=1,
        )  # (N, horizon, C)
        return preds


class DLinearModel(ForecastModel):
    """DLinear: decompose into trend + seasonal, apply separate linear maps.

    Faithful to the TSLib reference (Zeng et al. 2023):
      - Gradient-based nn.Linear (not lstsq) with 1/seq_len weight init
      - Channel-independent: shared linear layers across C channels
      - Moving-average decomposition (kernel_size=25, edge padding)

    Parameters
    ----------
    horizon : int
    kernel_size : int
        Moving-average window for trend extraction (default 25).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "DLinear"

    def __init__(self, horizon: int, kernel_size: int = 25,
                 epochs: int = 30, lr: float = 1e-2,
                 batch_size: int = 32, device: Optional[str] = None):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for DLinearModel")
        self.horizon = horizon
        self.kernel_size = kernel_size
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._linear_seasonal: Optional[nn.Linear] = None
        self._linear_trend: Optional[nn.Linear] = None
        self._ctx: int = 0

    # ------------------------------------------------------------------
    def _moving_average(self, x: "torch.Tensor") -> "torch.Tensor":
        """Moving average along time axis.  x: (B, T, C) → (B, T, C)."""
        B, T, C = x.shape
        k = self.kernel_size
        pad_l = k // 2
        pad_r = k - 1 - pad_l
        # Edge (replicate) padding on time dimension
        x_pad = F.pad(x.permute(0, 2, 1), (pad_l, pad_r), mode="replicate")  # (B, C, T+k-1)
        trend = F.avg_pool1d(x_pad, kernel_size=k, stride=1, padding=0)       # (B, C, T)
        return trend.permute(0, 2, 1)                                          # (B, T, C)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "DLinearModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape
        self._ctx = ctx

        # Shared linear layers (channel-independent: operates on each C independently)
        self._linear_seasonal = nn.Linear(ctx, self.horizon).to(self.device)
        self._linear_trend    = nn.Linear(ctx, self.horizon).to(self.device)

        # TSLib initialization: 1/seq_len  (uniform average prior)
        nn.init.constant_(self._linear_seasonal.weight, 1.0 / ctx)
        nn.init.constant_(self._linear_trend.weight,    1.0 / ctx)
        nn.init.zeros_(self._linear_seasonal.bias)
        nn.init.zeros_(self._linear_trend.bias)

        optimizer = torch.optim.AdamW(
            list(self._linear_seasonal.parameters()) +
            list(self._linear_trend.parameters()),
            lr=self.lr, weight_decay=1e-4,
        )
        loss_fn = nn.MSELoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
            ),
            batch_size=self.batch_size, shuffle=True, drop_last=False,
        )

        self._linear_seasonal.train()
        self._linear_trend.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                trend = self._moving_average(xb)          # (B, T, C)
                seasonal = xb - trend

                # Channel-independent: (B, T, C) → permute → (B, C, T) → linear → (B, C, H)
                t_out = self._linear_trend(trend.permute(0, 2, 1))      # (B, C, H)
                s_out = self._linear_seasonal(seasonal.permute(0, 2, 1))
                pred = (t_out + s_out).permute(0, 2, 1)                 # (B, H, C)

                optimizer.zero_grad()
                loss_fn(pred, yb).backward()
                nn.utils.clip_grad_norm_(
                    list(self._linear_seasonal.parameters()) +
                    list(self._linear_trend.parameters()), 1.0)
                optimizer.step()

        self._linear_seasonal.eval()
        self._linear_trend.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._linear_seasonal is not None, "Call fit() first."
        with torch.no_grad():
            xb = torch.tensor(X, dtype=torch.float32).to(self.device)
            trend = self._moving_average(xb)
            seasonal = xb - trend
            t_out = self._linear_trend(trend.permute(0, 2, 1))
            s_out = self._linear_seasonal(seasonal.permute(0, 2, 1))
            pred = (t_out + s_out).permute(0, 2, 1)      # (B, H, C)
        return pred.cpu().numpy()
