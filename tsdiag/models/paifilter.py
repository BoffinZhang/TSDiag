"""PaiFilter adapter for TSDiag.

Faithful to the SynTSBench reference implementation (Yi et al. 2024, FilterNet):
  - Circular convolution filter in frequency domain (learnable weight w)
  - MLP head: embed_size → hidden_size → pred_len
  - RevIN normalization (affine=True)

SynTSBench Table 18 hyperparams: hidden_size=256, lr=0.01, epochs=30.
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from tsdiag.models.base import ForecastModel

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# RevIN (matches SynTSBench/layers/RevIN.py)
# ---------------------------------------------------------------------------

class _RevIN(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta  = nn.Parameter(torch.zeros(num_features))

    def norm(self, x: "torch.Tensor") -> "torch.Tensor":
        self._mean  = x.mean(dim=1, keepdim=True).detach()
        self._stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self._mean) / self._stdev
        if self.affine:
            x = x * self.gamma + self.beta
        return x

    def denorm(self, x: "torch.Tensor") -> "torch.Tensor":
        if self.affine:
            x = (x - self.beta) / (self.gamma + self.eps * self.eps)
        return x * self._stdev + self._mean


# ---------------------------------------------------------------------------
# PaiFilter network
# ---------------------------------------------------------------------------

class _PaiFilterNet(nn.Module if _TORCH_AVAILABLE else object):
    """PaiFilter: learnable circular convolution filter + MLP head."""

    def __init__(self, seq_len: int, pred_len: int, C: int, hidden_size: int = 256):
        super().__init__()
        self.embed_size = seq_len
        self.revin = _RevIN(C, affine=True)

        # Learnable frequency-domain filter weight  (1, seq_len)
        self.w = nn.Parameter(0.02 * torch.randn(1, seq_len))

        # MLP head: embed_size → hidden_size → pred_len
        self.fc = nn.Sequential(
            nn.Linear(seq_len, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, pred_len),
        )

    def _circular_conv(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, C, T) → (B, C, T)  via circular convolution with w."""
        X = torch.fft.rfft(x, dim=2, norm="ortho")
        W = torch.fft.rfft(self.w, dim=1, norm="ortho")
        return torch.fft.irfft(X * W, n=self.embed_size, dim=2, norm="ortho")

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, pred_len, C)"""
        x = self.revin.norm(x)
        x = x.permute(0, 2, 1)              # (B, C, T)
        x = self._circular_conv(x)           # (B, C, T)
        x = self.fc(x)                       # (B, C, pred_len)
        x = x.permute(0, 2, 1)              # (B, pred_len, C)
        x = self.revin.denorm(x)
        return x


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class PaiFilterModel(ForecastModel):
    """PaiFilter adapter for TSDiag (SynTSBench-faithful).

    Parameters follow SynTSBench Table 18:
      hidden_size=256, lr=0.01, epochs=30.

    Parameters
    ----------
    horizon : int
    hidden_size : int   MLP hidden dimension (default 256).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "PaiFilter"

    def __init__(
        self,
        horizon: int,
        hidden_size: int = 256,
        epochs: int = 30,
        lr: float = 1e-2,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for PaiFilterModel")
        self.horizon     = horizon
        self.hidden_size = hidden_size
        self.epochs      = epochs
        self.lr          = lr
        self.batch_size  = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "PaiFilterModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _PaiFilterNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            hidden_size=self.hidden_size,
        ).to(self.device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn   = nn.MSELoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
            ),
            batch_size=self.batch_size, shuffle=True, drop_last=False,
        )

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss_fn(net(xb), yb).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        self._net = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._net is not None, "Call fit() first."
        self._net.eval()
        with torch.no_grad():
            out = self._net(torch.tensor(X, dtype=torch.float32).to(self.device))
        return out.cpu().numpy()
