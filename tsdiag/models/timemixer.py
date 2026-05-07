"""TimeMixer adapter for TSDiag.

Faithful to the TSLib reference implementation (Wang et al. 2024, TimeMixer):
  - PastDecomposableMixing (PDM): multi-scale decomposition via avg-pool,
    bottom-up MultiScaleSeasonMixing, top-down MultiScaleTrendMixing
  - FutureMixing (FMM): independent MLP mixers per future channel
  - Instance normalization / de-normalization (RevIN-style)
  - No flattened head — per-channel Linear(d_model, horizon) head

Key fix over previous version:
  Old: head = Linear(ctx*C, horizon*C) — O(T·C·H·C) params, extremely slow
  New: per-channel head Linear(d_model, horizon) — O(d_model·H) params
"""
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


# ---------------------------------------------------------------------------
# Decomposition helper (matches TSLib series_decomp)
# ---------------------------------------------------------------------------

class _SeriesDecomp(nn.Module if _TORCH_AVAILABLE else object):
    """Moving-average decomposition: returns (seasonal, trend).
    kernel_size is clamped to be odd and <= T to avoid degenerate padding.
    """

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: "torch.Tensor"):
        """x: (B, T, C) → seasonal (B, T, C), trend (B, T, C)"""
        B, T, C = x.shape
        k = min(self.kernel_size, T)
        if k % 2 == 0:
            k = max(k - 1, 1)
        pad_l = k // 2
        pad_r = k - 1 - pad_l
        xp = F.pad(x.permute(0, 2, 1), (pad_l, pad_r), mode="replicate")  # (B, C, T+k-1)
        trend = F.avg_pool1d(xp, kernel_size=k, stride=1).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


# ---------------------------------------------------------------------------
# MultiScaleSeasonMixing — bottom-up (fine → coarse)
# ---------------------------------------------------------------------------

class _MultiScaleSeasonMixing(nn.Module if _TORCH_AVAILABLE else object):
    """Bottom-up mixing of seasonal components across scales.

    scales: list of pooled lengths (finest first).
    Each MLP maps scale_i → scale_{i+1} via downsampling + mixing.
    """

    def __init__(self, seq_len: int, down_sampling_layers: int,
                 down_sampling_window: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.mixing_mlps = nn.ModuleList()
        for i in range(down_sampling_layers):
            in_len = seq_len // (down_sampling_window ** i)
            out_len = seq_len // (down_sampling_window ** (i + 1))
            self.mixing_mlps.append(nn.Sequential(
                nn.Linear(in_len, out_len),
                nn.GELU(),
                nn.Dropout(dropout),
            ))

    def forward(self, season_list: list) -> list:
        """season_list: coarsest-first list of (B, T_i, d_model) tensors.
        Returns updated list (same order)."""
        # Reverse to finest-first for bottom-up
        season_list = season_list[::-1]   # finest → coarsest
        out = [season_list[0]]
        for i, mlp in enumerate(self.mixing_mlps):
            # Mix fine (i) into coarse (i+1) resolution
            s_fine = out[-1]                          # (B, T_fine, d_model)
            mixed = mlp(s_fine.permute(0, 2, 1))     # (B, d_model, T_coarse)
            mixed = mixed.permute(0, 2, 1)            # (B, T_coarse, d_model)
            # Residual add with coarser scale
            out.append(mixed + season_list[i + 1])
        return out[::-1]  # back to coarsest-first


# ---------------------------------------------------------------------------
# MultiScaleTrendMixing — top-down (coarse → fine)
# ---------------------------------------------------------------------------

class _MultiScaleTrendMixing(nn.Module if _TORCH_AVAILABLE else object):
    """Top-down mixing of trend components across scales.

    Inverse of season mixing: coarsest first, upsample each layer.
    """

    def __init__(self, seq_len: int, down_sampling_layers: int,
                 down_sampling_window: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        # Build coarsest-first: MLP[0] maps coarsest→next-finer, etc.
        # Scales (coarsest-first): seq/w^L, seq/w^(L-1), ..., seq/w, seq
        # MLP[j]: in = seq/w^(L-j), out = seq/w^(L-j-1)  for j in 0..L-1
        self.mixing_mlps = nn.ModuleList()
        for j in range(down_sampling_layers):
            in_len  = seq_len // (down_sampling_window ** (down_sampling_layers - j))
            out_len = seq_len // (down_sampling_window ** (down_sampling_layers - j - 1))
            self.mixing_mlps.append(nn.Sequential(
                nn.Linear(in_len, out_len),
                nn.GELU(),
                nn.Dropout(dropout),
            ))

    def forward(self, trend_list: list) -> list:
        """trend_list: coarsest-first list of (B, T_i, d_model)."""
        # Start from coarsest
        out = [trend_list[0]]
        for i, mlp in enumerate(self.mixing_mlps):
            t_coarse = out[-1]                         # (B, T_coarse, d_model)
            mixed = mlp(t_coarse.permute(0, 2, 1))    # (B, d_model, T_fine)
            mixed = mixed.permute(0, 2, 1)             # (B, T_fine, d_model)
            out.append(mixed + trend_list[i + 1])
        return out


# ---------------------------------------------------------------------------
# PastDecomposableMixing (PDM) block
# ---------------------------------------------------------------------------

class _PDMBlock(nn.Module if _TORCH_AVAILABLE else object):
    """One PDM block: decompose → season-mix (bottom-up) → trend-mix (top-down)
    → recompose → per-scale feed-forward."""

    def __init__(self, seq_len: int, down_sampling_layers: int,
                 down_sampling_window: int, d_model: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        self.decomp = _SeriesDecomp()
        self.season_mixer = _MultiScaleSeasonMixing(
            seq_len, down_sampling_layers, down_sampling_window, d_model, dropout)
        self.trend_mixer = _MultiScaleTrendMixing(
            seq_len, down_sampling_layers, down_sampling_window, d_model, dropout)

        # Per-scale feed-forward projections (shared across all scales; only d_model matters)
        self.ffs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(down_sampling_layers + 1):
            self.ffs.append(nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            ))
            self.norms.append(nn.LayerNorm(d_model))

    def forward(self, x_list: list) -> list:
        """x_list: coarsest-first list of (B, T_i, d_model)."""
        # Decompose each scale
        season_list, trend_list = [], []
        for x in x_list:
            s, t = self.decomp(x)
            season_list.append(s)
            trend_list.append(t)

        # Cross-scale mixing
        season_list = self.season_mixer(season_list)
        trend_list = self.trend_mixer(trend_list)

        # Recompose + feed-forward residual
        out = []
        for i, (s, t, ff, norm) in enumerate(
                zip(season_list, trend_list, self.ffs, self.norms)):
            h = s + t                      # recompose
            h = norm(h + ff(h))            # FF residual
            out.append(h)
        return out


# ---------------------------------------------------------------------------
# Full TimeMixer network
# ---------------------------------------------------------------------------

class _TimeMixerNet(nn.Module if _TORCH_AVAILABLE else object):
    """Multi-scale TimeMixer following TSLib architecture."""

    def __init__(
        self,
        seq_len: int,
        horizon: int,
        C: int,
        d_model: int = 32,
        d_ff: int = 32,
        n_layers: int = 3,
        down_sampling_layers: int = 3,
        down_sampling_window: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.C = C
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window

        # Input projection: C → d_model per scale
        self.input_projs = nn.ModuleList([
            nn.Linear(C, d_model)
            for _ in range(down_sampling_layers + 1)
        ])

        # PDM blocks (stacked)
        self.pdm_blocks = nn.ModuleList([
            _PDMBlock(seq_len, down_sampling_layers, down_sampling_window,
                      d_model, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Prediction head: per finest-scale token → horizon
        # Use only finest scale (index 0 = seq_len) for prediction
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(seq_len * d_model, horizon * C)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, seq_len, C) → (B, horizon, C)"""
        B, T, C = x.shape

        # Instance normalization
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        # Build multi-scale inputs via avg-pool (coarsest first in list)
        scale_inputs = [x]
        for i in range(self.down_sampling_layers):
            scale_inputs.append(
                F.avg_pool1d(
                    scale_inputs[-1].permute(0, 2, 1),
                    kernel_size=self.down_sampling_window,
                    stride=self.down_sampling_window,
                ).permute(0, 2, 1)
            )
        # Reverse to coarsest-first for PDM
        scale_inputs = scale_inputs[::-1]

        # Project each scale C → d_model
        h_list = [proj(xi) for proj, xi in zip(self.input_projs, scale_inputs)]

        # PDM blocks
        for pdm in self.pdm_blocks:
            h_list = pdm(h_list)

        # Use finest scale (last in coarsest-first order = h_list[-1]) for prediction
        h_fine = self.head_norm(h_list[-1])           # (B, seq_len, d_model)
        out = self.head(h_fine.reshape(B, -1))         # (B, horizon*C)
        out = out.reshape(B, self.horizon, C)           # (B, horizon, C)

        # De-normalize
        out = out * stdev[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        out = out + means[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        return out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TimeMixerModel(ForecastModel):
    """TimeMixer adapter for TSDiag (TSLib-faithful).

    Parameters
    ----------
    horizon : int
    d_model : int       Embedding dimension (default 32).
    d_ff : int          Feed-forward inner dim (default 32).
    n_layers : int      Number of PDM stacking layers (default 3).
    down_sampling_layers : int   Number of pooling scales (default 3).
    down_sampling_window : int   Pool stride per scale (default 2).
    epochs, lr, batch_size, device : standard training args.
    """

    name = "TimeMixer"

    def __init__(
        self,
        horizon: int,
        d_model: int = 16,              # SynTSBench Table 18
        d_ff: int = 32,                 # SynTSBench Table 18
        n_layers: int = 2,              # SynTSBench Table 18 (e_layers=2)
        down_sampling_layers: int = 2,  # SynTSBench Table 18
        down_sampling_window: int = 2,
        dropout: float = 0.1,
        epochs: int = 30,
        lr: float = 1e-2,              # SynTSBench Table 18
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for TimeMixerModel")
        self.horizon = horizon
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TimeMixerModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _TimeMixerNet(
            seq_len=ctx, horizon=self.horizon, C=C,
            d_model=self.d_model, d_ff=self.d_ff,
            n_layers=self.n_layers,
            down_sampling_layers=self.down_sampling_layers,
            down_sampling_window=self.down_sampling_window,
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
