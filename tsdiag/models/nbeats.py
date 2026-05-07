"""N-BEATS and N-HiTS model adapters.

N-BEATS: Neural Basis Expansion Analysis for Time Series (Oreshkin et al. 2019).
N-HiTS: Neural Hierarchical Interpolation for Time Series (Challu et al. 2022).

Both models use a stack-of-blocks architecture with residual backcast subtraction.
N-HiTS adds multi-resolution max-pooling on the input before each block.
"""
from __future__ import annotations

from typing import Optional, List
import numpy as np

from tsdiag.models.base import ForecastModel

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# PyTorch block definitions
# ---------------------------------------------------------------------------

class _NBEATSBlock(nn.Module if _TORCH_AVAILABLE else object):
    """Single N-BEATS fully-connected block.

    Produces backcast (reconstruction) and forecast from flattened input.
    """

    def __init__(self, input_size: int, hidden: int, horizon: int,
                 pool_size: int = 1):
        super().__init__()
        self.pool_size = pool_size
        pooled_size = input_size // pool_size if pool_size > 1 else input_size

        self.fc = nn.Sequential(
            nn.Linear(pooled_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.backcast_head = nn.Linear(hidden, pooled_size)
        self.forecast_head = nn.Linear(hidden, horizon)

        # Upsample backcast back to input_size if pooled
        if pool_size > 1:
            self.upsample = nn.Linear(pooled_size, input_size)
        else:
            self.upsample = None

    def forward(self, x: "torch.Tensor"):
        """
        x : (B, input_size)
        returns: backcast (B, input_size), forecast (B, horizon)
        """
        h = x
        if self.pool_size > 1:
            # Max pooling along last dim
            B, L = x.shape
            # Pad to multiple of pool_size
            pad = (-L) % self.pool_size
            if pad > 0:
                h = torch.cat([h, h[:, -pad:]], dim=1)
            h = h.reshape(B, -1, self.pool_size).max(dim=-1).values  # (B, L//pool)

        theta = self.fc(h)
        backcast_pooled = self.backcast_head(theta)
        forecast = self.forecast_head(theta)

        if self.upsample is not None:
            backcast = self.upsample(backcast_pooled)
        else:
            backcast = backcast_pooled

        return backcast, forecast


class _NBEATSNet(nn.Module if _TORCH_AVAILABLE else object):
    """Full N-BEATS stack."""

    def __init__(self, context_len: int, horizon: int, C: int,
                 stacks: int, blocks_per_stack: int, hidden: int,
                 pool_sizes: Optional[List[int]] = None):
        super().__init__()
        self.context_len = context_len
        self.horizon = horizon
        self.C = C
        input_size = context_len  # per-channel

        if pool_sizes is None:
            pool_sizes = [1] * stacks

        self.blocks = nn.ModuleList()
        for s in range(stacks):
            ps = pool_sizes[s]
            for _ in range(blocks_per_stack):
                self.blocks.append(_NBEATSBlock(input_size, hidden, horizon, ps))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        x : (B, context_len, C)
        returns : (B, horizon, C)
        """
        B, T, C = x.shape
        # Process each channel independently, then stack
        outs = []
        for c in range(C):
            residual = x[:, :, c]  # (B, T)
            forecast = torch.zeros(B, self.horizon, device=x.device)
            for block in self.blocks:
                backcast, f = block(residual)
                residual = residual - backcast
                forecast = forecast + f
            outs.append(forecast)
        # (B, horizon, C)
        return torch.stack(outs, dim=2)


# ---------------------------------------------------------------------------
# N-BEATS Adapter
# ---------------------------------------------------------------------------

class NBEATSModel(ForecastModel):
    """N-BEATS adapter for TSDiag.

    Parameters
    ----------
    horizon : int
    stacks : int
        Number of stacks (default 2).
    blocks : int
        Blocks per stack (default 3).
    hidden : int
        Hidden units per FC layer (default 256).
    epochs : int
    lr : float
    batch_size : int
    device : str or None
    """

    name = "NBEATS"

    def __init__(
        self,
        horizon: int,
        stacks: int = 3,       # SynTSBench: seasonality/trend/identity
        blocks: int = 3,       # SynTSBench: nblocks=[3,3,3]
        hidden: int = 512,     # SynTSBench: mlp_units=512
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for NBEATSModel")
        self.horizon = horizon
        self.stacks = stacks
        self.blocks = blocks
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "NBEATSModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _NBEATSNet(
            context_len=ctx, horizon=self.horizon, C=C,
            stacks=self.stacks, blocks_per_stack=self.blocks, hidden=self.hidden,
        ).to(self.device)

        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t),
            batch_size=self.batch_size, shuffle=True, drop_last=False,
        )

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                pred = net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        self._net = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._net is not None, "Call fit() first."
        self._net.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_hat = self._net(X_t)
        return y_hat.cpu().numpy()


# ---------------------------------------------------------------------------
# N-HiTS Net (multi-resolution pooling per stack)
# ---------------------------------------------------------------------------

class _NHiTSNet(nn.Module if _TORCH_AVAILABLE else object):
    """N-HiTS: N-BEATS with multi-resolution max-pooling per stack."""

    def __init__(self, context_len: int, horizon: int, C: int,
                 stacks: int, blocks_per_stack: int, hidden: int):
        super().__init__()
        self.horizon = horizon
        self.C = C

        # Pool sizes increase per stack: 1, 2, 4, ...
        pool_sizes = [2 ** s for s in range(stacks)]

        self.blocks = nn.ModuleList()
        for s in range(stacks):
            ps = pool_sizes[s]
            for _ in range(blocks_per_stack):
                self.blocks.append(_NBEATSBlock(context_len, hidden, horizon, ps))
        self.stacks = stacks
        self.blocks_per_stack = blocks_per_stack

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        B, T, C = x.shape
        outs = []
        for c in range(C):
            residual = x[:, :, c]
            forecast = torch.zeros(B, self.horizon, device=x.device)
            for block in self.blocks:
                backcast, f = block(residual)
                residual = residual - backcast
                forecast = forecast + f
            outs.append(forecast)
        return torch.stack(outs, dim=2)


class NHiTSModel(ForecastModel):
    """N-HiTS adapter for TSDiag.

    Parameters
    ----------
    horizon : int
    stacks : int
        Number of stacks, one pool-size per stack: 1,2,4,... (default 3).
    hidden : int
        Hidden units (default 256).
    epochs, lr, batch_size, device : standard training hyperparameters.
    """

    name = "NHiTS"

    def __init__(
        self,
        horizon: int,
        stacks: int = 3,       # SynTSBench: identity×3
        blocks: int = 1,       # SynTSBench: nblocks=[1,1,1]
        hidden: int = 512,     # SynTSBench: mlp_units=512
        epochs: int = 50,      # SynTSBench: max_steps=1500 ≈ 50 epochs with typical loader
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for NHiTSModel")
        self.horizon = horizon
        self.stacks = stacks
        self.blocks = blocks
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "NHiTSModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _NHiTSNet(
            context_len=ctx, horizon=self.horizon, C=C,
            stacks=self.stacks, blocks_per_stack=self.blocks, hidden=self.hidden,
        ).to(self.device)

        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t),
            batch_size=self.batch_size, shuffle=True, drop_last=False,
        )

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                pred = net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        self._net = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._net is not None, "Call fit() first."
        self._net.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_hat = self._net(X_t)
        return y_hat.cpu().numpy()
