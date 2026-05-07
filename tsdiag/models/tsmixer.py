"""TSMixer adapter for TSDiag.

Faithful to the TSLib reference implementation (Chen et al. 2023, TSMixer):
  - ResBlock: temporal MLP (seq_len→d_model→seq_len) + channel MLP (C→d_model→C)
    with residual connections and ReLU activations
  - Stacked e_layers ResBlocks
  - Final projection: Linear(seq_len, pred_len) applied channel-wise
  - NO instance normalization (by design — TSMixer avoids RevIN for amplitude fidelity)

Note from TSLib: TSMixer operates on raw (unnormalized) data, which is intentional.
SynTSBench Table 18 hyperparams: d_model=512, e_layers=2, lr=0.001, epochs=30.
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
# ResBlock (matches TSLib models/TSMixer.py ResBlock)
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module if _TORCH_AVAILABLE else object):
    """TSMixer residual block: temporal mixing + channel mixing."""

    def __init__(self, seq_len: int, C: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        # Temporal MLP: operates on time axis per channel  (B, C, T) → ...
        self.temporal = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.ReLU(),
            nn.Linear(d_model, seq_len),
            nn.Dropout(dropout),
        )
        # Channel MLP: operates on channel axis per time step  (B, T, C) → ...
        self.channel = nn.Sequential(
            nn.Linear(C, d_model),
            nn.ReLU(),
            nn.Linear(d_model, C),
            nn.Dropout(dropout),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, T, C)"""
        # Temporal mixing: apply linear over time axis per channel
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        # Channel mixing: apply linear over channel axis per time step
        x = x + self.channel(x)
        return x


# ---------------------------------------------------------------------------
# Full TSMixer network
# ---------------------------------------------------------------------------

class _TSMixerNet(nn.Module if _TORCH_AVAILABLE else object):
    """Stacked ResBlocks + Linear projection head."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 d_model: int = 512, e_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len

        self.blocks = nn.ModuleList([
            _ResBlock(seq_len, C, d_model, dropout)
            for _ in range(e_layers)
        ])

        # Project time axis: seq_len → pred_len  (channel-independent)
        self.projection = nn.Linear(seq_len, pred_len)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, pred_len, C)"""
        for block in self.blocks:
            x = block(x)
        # (B, T, C) → permute (B, C, T) → linear → (B, C, H) → permute (B, H, C)
        out = self.projection(x.transpose(1, 2)).transpose(1, 2)
        return out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TSMixerModel(ForecastModel):
    """TSMixer adapter for TSDiag (TSLib-faithful).

    Parameters follow SynTSBench Table 18:
      d_model=512, e_layers=2, lr=0.001, epochs=30.

    Note: TSMixer intentionally does NOT use instance normalization (RevIN),
    as preserving absolute scale is important for amplitude-dependent patterns.

    Parameters
    ----------
    horizon : int
    d_model : int       Hidden dimension for MLP layers (default 512).
    e_layers : int      Number of ResBlocks (default 2).
    dropout : float     Dropout rate (default 0.1).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "TSMixer"

    def __init__(
        self,
        horizon: int,
        d_model: int = 512,
        e_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for TSMixerModel")
        self.horizon  = horizon
        self.d_model  = d_model
        self.e_layers = e_layers
        self.dropout  = dropout
        self.epochs   = epochs
        self.lr       = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TSMixerModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _TSMixerNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            d_model=self.d_model, e_layers=self.e_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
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
