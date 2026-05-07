"""Mamba adapter for TSDiag.

Faithful to the TSLib reference implementation (Gu & Dao 2023, TSLib Mamba.py):
  - Single (or stacked) Mamba block applied to the full time sequence
  - out_layer = Linear(d_model, C) applied to ALL time steps
  - Return x_out[:, -horizon:, :]  — slice the last pred_len outputs
  - Instance normalization / de-normalization (RevIN-style)

Key fix over previous version:
  Old: predict from last time step only: h[:, -1, :] → Linear → (B, H*C)
  New: project all steps → (B, T, C), slice → (B, H, C)  (matches TSLib)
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

_MAMBA_AVAILABLE = False
try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Mamba network
# ---------------------------------------------------------------------------

class _MambaNet(nn.Module if _TORCH_AVAILABLE else object):
    """Stacked Mamba blocks with instance norm + per-step output projection."""

    def __init__(self, context_len: int, horizon: int, C: int,
                 d_model: int = 64, n_layers: int = 2,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.horizon = horizon

        # Input projection: C → d_model
        self.input_proj = nn.Linear(C, d_model)

        # Stacked Mamba blocks with pre-norm residual
        self.layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        # Per-timestep output projection (matches TSLib out_layer, bias=False)
        self.out_layer = nn.Linear(d_model, C, bias=False)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, horizon, C)"""
        # Instance normalization
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        # Embed
        h = self.input_proj(x)                          # (B, T, d_model)

        # Mamba blocks with pre-norm residual
        for layer, norm in zip(self.layers, self.norms):
            h = h + layer(norm(h))

        # Per-step projection → slice last horizon steps  (matches TSLib)
        out = self.out_layer(h)                         # (B, T, C)
        out = out[:, -self.horizon:, :]                 # (B, horizon, C)

        # De-normalize
        out = out * stdev + means
        return out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class MambaModel(ForecastModel):
    """Mamba adapter for TSDiag (TSLib-faithful).

    Parameters
    ----------
    horizon : int
    d_model : int       Embedding dimension (default 64).
    n_layers : int      Number of stacked Mamba blocks (default 2).
    d_state : int       SSM state size (default 16).
    d_conv : int        Local convolution width (default 4).
    expand : int        Block expansion factor (default 2).
    epochs, lr, batch_size, device : standard training args.
    """

    name = "Mamba"

    def __init__(
        self,
        horizon: int,
        d_model: int = 64,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 256,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for MambaModel")
        if not _MAMBA_AVAILABLE:
            raise ImportError("mamba_ssm required: pip install mamba_ssm")
        self.horizon = horizon
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "MambaModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _MambaNet(
            context_len=ctx, horizon=self.horizon, C=C,
            d_model=self.d_model, n_layers=self.n_layers,
            d_state=self.d_state, d_conv=self.d_conv, expand=self.expand,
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
