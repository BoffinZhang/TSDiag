"""TexFilter adapter for TSDiag.

Faithful to the SynTSBench reference implementation (Yi et al. 2024, FilterNet):
  - Token embedding: Linear(seq_len, embed_size) per channel
  - Frequency-domain complex filter (learnable w, w1, bias)
    applied across the channel dimension after rfft
  - Layer norm + MLP + output projection
  - RevIN normalization (affine=True)

SynTSBench Table 18 hyperparams: embed_size=512, hidden_size=512, lr=0.001, epochs=30.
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
# RevIN
# ---------------------------------------------------------------------------

class _RevIN(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta  = nn.Parameter(torch.zeros(num_features))

    def norm(self, x):
        self._mean  = x.mean(1, keepdim=True).detach()
        self._stdev = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self._mean) / self._stdev
        if self.affine:
            x = x * self.gamma + self.beta
        return x

    def denorm(self, x):
        if self.affine:
            x = (x - self.beta) / (self.gamma + self.eps * self.eps)
        return x * self._stdev + self._mean


# ---------------------------------------------------------------------------
# TexFilter network
# ---------------------------------------------------------------------------

class _TexFilterNet(nn.Module if _TORCH_AVAILABLE else object):
    """TexFilter: channel-wise complex filter in frequency domain."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 embed_size: int = 512, hidden_size: int = 512,
                 dropout: float = 0.1, sparsity_threshold: float = 0.01):
        super().__init__()
        self.embed_size = embed_size
        self.sparsity_threshold = sparsity_threshold
        self.scale = 0.02

        self.revin = _RevIN(C, affine=True)

        # Token embedding: (B, C, T) → (B, C, embed_size)
        self.embedding = nn.Linear(seq_len, embed_size)

        # Complex filter parameters (matches SynTSBench TexFilter.texfilter)
        self.w  = nn.Parameter(self.scale * torch.randn(2, embed_size))
        self.w1 = nn.Parameter(self.scale * torch.randn(2, embed_size))
        self.rb1 = nn.Parameter(self.scale * torch.randn(embed_size))
        self.ib1 = nn.Parameter(self.scale * torch.randn(embed_size))
        self.rb2 = nn.Parameter(self.scale * torch.randn(embed_size))
        self.ib2 = nn.Parameter(self.scale * torch.randn(embed_size))

        self.layernorm  = nn.LayerNorm(embed_size)
        self.layernorm1 = nn.LayerNorm(embed_size)
        self.dropout    = nn.Dropout(dropout)

        self.fc = nn.Sequential(
            nn.Linear(embed_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, embed_size),
        )
        self.output = nn.Linear(embed_size, pred_len)

    def _texfilter(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: complex (B, C//2+1, embed_size) → complex (B, C//2+1, embed_size)"""
        o1_real = F.relu(
            torch.einsum("bid,d->bid", x.real, self.w[0]) -
            torch.einsum("bid,d->bid", x.imag, self.w[1]) + self.rb1
        )
        o1_imag = F.relu(
            torch.einsum("bid,d->bid", x.imag, self.w[0]) +
            torch.einsum("bid,d->bid", x.real, self.w[1]) + self.ib1
        )
        o2_real = (
            torch.einsum("bid,d->bid", o1_real, self.w1[0]) -
            torch.einsum("bid,d->bid", o1_imag, self.w1[1]) + self.rb2
        )
        o2_imag = (
            torch.einsum("bid,d->bid", o1_imag, self.w1[0]) +
            torch.einsum("bid,d->bid", o1_real, self.w1[1]) + self.ib2
        )
        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        return torch.view_as_complex(y)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, pred_len, C)"""
        B, T, C = x.shape
        x = self.revin.norm(x)

        # (B, T, C) → (B, C, T) → embed → (B, C, embed_size)
        x = x.permute(0, 2, 1)
        x = self.embedding(x)      # (B, C, embed_size)
        x = self.layernorm(x)

        # FFT along channel dim: (B, C, E) → (B, C//2+1, E) complex
        x = torch.fft.rfft(x, dim=1, norm="ortho")
        weight = self._texfilter(x)
        x = x * weight
        x = torch.fft.irfft(x, n=C, dim=1, norm="ortho")  # (B, C, embed_size)

        x = self.layernorm1(x)
        x = self.dropout(x)
        x = self.fc(x)             # (B, C, embed_size)
        x = self.output(x)         # (B, C, pred_len)
        x = x.permute(0, 2, 1)    # (B, pred_len, C)

        x = self.revin.denorm(x)
        return x


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TexFilterModel(ForecastModel):
    """TexFilter adapter for TSDiag (SynTSBench-faithful).

    Parameters follow SynTSBench Table 18:
      embed_size=512, hidden_size=512, lr=0.001, epochs=30.

    Parameters
    ----------
    horizon : int
    embed_size : int    Frequency embedding dimension (default 512).
    hidden_size : int   MLP hidden dimension (default 512).
    dropout : float     Dropout rate (default 0.1).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "TexFilter"

    def __init__(
        self,
        horizon: int,
        embed_size: int = 512,
        hidden_size: int = 512,
        dropout: float = 0.1,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for TexFilterModel")
        self.horizon     = horizon
        self.embed_size  = embed_size
        self.hidden_size = hidden_size
        self.dropout     = dropout
        self.epochs      = epochs
        self.lr          = lr
        self.batch_size  = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TexFilterModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _TexFilterNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            embed_size=self.embed_size, hidden_size=self.hidden_size,
            dropout=self.dropout,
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
