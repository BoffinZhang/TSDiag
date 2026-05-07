"""iTransformer adapter for TSDiag.

Faithful to TSLib reference (Liu et al. 2023, iTransformer):
  - Variable-as-token: (B, T, C) → (B, C, T) → Linear(T, d_model)
  - TransformerEncoder over C tokens (inter-variable attention)
  - Head: Linear(d_model, horizon) per token
  - Instance normalization / de-normalization (RevIN-style, as in TSLib)

Note: for C=1 (univariate), attention over 1 token degrades to a single
      feedforward layer — inter-variable advantage disappears.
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


class _iTransformerNet(nn.Module if _TORCH_AVAILABLE else object):
    """iTransformer with instance normalization."""

    def __init__(
        self,
        context_len: int,
        horizon: int,
        C: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon

        # DataEmbedding_inverted: project each variable's time series to d_model
        self.input_proj = nn.Linear(context_len, d_model)

        # Learnable positional embedding for C tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, C, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Projection head: d_model → horizon per variable token
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, horizon, C)"""
        # Instance normalization (matches TSLib iTransformer.forecast)
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        # Transpose: (B, C, T) — each variable is a token
        x = x.permute(0, 2, 1)              # (B, C, T)

        # Embed: T → d_model
        x = self.input_proj(x) + self.pos_embed   # (B, C, d_model)

        # Attention over variable tokens
        x = self.encoder(x)                  # (B, C, d_model)

        # Predict horizon per token
        x = self.head(x)                     # (B, C, horizon)
        x = x.permute(0, 2, 1)              # (B, horizon, C)

        # De-normalize
        x = x * stdev[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        x = x + means[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        return x


class iTransformerModel(ForecastModel):
    """iTransformer adapter for TSDiag (TSLib-faithful).

    Parameters
    ----------
    horizon : int
    d_model, n_heads, n_layers, d_ff : architecture hyperparameters.
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "iTransformer"

    def __init__(
        self,
        horizon: int,
        d_model: int = 512,    # SynTSBench Table 18
        n_heads: int = 8,      # SynTSBench Table 18
        n_layers: int = 3,     # SynTSBench Table 18
        d_ff: int = 512,       # SynTSBench Table 18
        dropout: float = 0.1,
        epochs: int = 30,
        lr: float = 5e-4,      # SynTSBench Table 18
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for iTransformerModel")
        self.horizon = horizon
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "iTransformerModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _iTransformerNet(
            context_len=ctx, horizon=self.horizon, C=C,
            d_model=self.d_model, n_heads=self.n_heads,
            n_layers=self.n_layers, d_ff=self.d_ff, dropout=self.dropout,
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

