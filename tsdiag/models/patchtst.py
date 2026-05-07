"""PatchTST adapter — faithful to TSLib reference (Nie et al. 2023).

Key fixes over previous version:
  - Instance normalization / de-normalization (RevIN-style, critical for non-stationary data)
  - Overlapping patches: stride=8, patch_len=16, ReplicationPad1d(stride) prefix
    head_nf = d_model * ((seq_len - patch_len) // stride + 2)
  - BatchNorm1d encoder norm (matches TSLib, not LayerNorm)
  - FlattenHead with separate Flatten + Linear (matches TSLib FlattenHead)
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
# PatchEmbedding  (matches TSLib layers/Embed.py PatchEmbedding)
# ---------------------------------------------------------------------------

class _PatchEmbedding(nn.Module if _TORCH_AVAILABLE else object):
    """Patch extraction + linear embedding + positional encoding.

    Input:  (B*C, T)  — one channel at a time
    Output: (B*C, n_patches, d_model)
    """

    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # Replicate-pad the right edge before unfolding
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1000, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: "torch.Tensor"):
        """x: (B*C, T) → (B*C, n_patches, d_model), n_patches"""
        x = self.padding_patch_layer(x)                      # (B*C, T+padding)
        x = x.unfold(dimension=-1, size=self.patch_len,
                      step=self.stride)                       # (B*C, n_patches, patch_len)
        n_p = x.shape[1]
        x = self.proj(x)                                      # (B*C, n_patches, d_model)
        x = self.drop(x + self.pos_embed[:, :n_p, :])
        return x, n_p


# ---------------------------------------------------------------------------
# PatchTST network  (matches TSLib models/PatchTST.py Model.forecast)
# ---------------------------------------------------------------------------

class _PatchTSTNet(nn.Module if _TORCH_AVAILABLE else object):
    """Channel-independent PatchTST with instance norm and overlapping patches."""

    def __init__(
        self,
        context_len: int,
        horizon: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon
        padding = stride   # ReplicationPad length = stride (TSLib default)

        # Patch embedding
        self.patch_embedding = _PatchEmbedding(d_model, patch_len, stride, padding, dropout)
        n_patches = (context_len - patch_len) // stride + 2  # after padding

        # Transformer encoder with BatchNorm1d (TSLib uses this, not LayerNorm)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
            norm=nn.Sequential(
                _Transpose(1, 2),
                nn.BatchNorm1d(d_model),
                _Transpose(1, 2),
            ),
        )

        # Flatten head
        head_nf = d_model * n_patches
        self.flatten = nn.Flatten(start_dim=-2)
        self.head = nn.Linear(head_nf, horizon)
        self.head_drop = nn.Dropout(dropout)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, horizon, C)"""
        B, T, C = x.shape

        # Instance normalization
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        # Channel-independent: (B, T, C) → (B*C, T)
        x = x.permute(0, 2, 1).reshape(B * C, T)

        # Patch embedding
        enc_out, n_vars = self.patch_embedding(x)             # (B*C, n_patches, d_model), n_patches

        # Transformer
        enc_out = self.encoder(enc_out)                        # (B*C, n_patches, d_model)

        # Reshape and head: (B, C, n_patches, d_model)
        enc_out = enc_out.reshape(B, C, enc_out.shape[-2], enc_out.shape[-1])
        enc_out = enc_out.permute(0, 1, 3, 2)                 # (B, C, d_model, n_patches)
        dec_out = self.head_drop(self.flatten(enc_out))        # (B, C, head_nf)
        dec_out = self.head(dec_out)                           # (B, C, horizon)
        dec_out = dec_out.permute(0, 2, 1)                    # (B, horizon, C)

        # De-normalize
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).expand(-1, self.horizon, -1)
        return dec_out


class _Transpose(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d0, d1):
        super().__init__()
        self.d0, self.d1 = d0, d1

    def forward(self, x):
        return x.transpose(self.d0, self.d1).contiguous()


# ---------------------------------------------------------------------------
# ForecastModel adapter
# ---------------------------------------------------------------------------

class PatchTSTModel(ForecastModel):
    """PatchTST adapter for TSDiag (TSLib-faithful).

    Parameters
    ----------
    horizon : int
    context_len : int   0 = auto-infer from fit() data.
    patch_len : int     Default 16 (TSLib default).
    stride : int        Default 8 (overlapping, TSLib default).
    d_model, n_heads, n_layers, epochs, lr, batch_size, device : standard args.
    """

    name = "PatchTST"

    def __init__(
        self,
        horizon: int,
        context_len: int = 0,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 512,     # SynTSBench Table 18
        n_heads: int = 4,
        n_layers: int = 3,      # SynTSBench Table 18
        d_ff: int = 2048,       # SynTSBench Table 18
        dropout: float = 0.1,
        lr: float = 1e-4,       # SynTSBench Table 18
        epochs: int = 30,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for PatchTSTModel")
        self.horizon = horizon
        self.context_len = context_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self._net: Optional[_PatchTSTNet] = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "PatchTSTModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _PatchTSTNet(
            context_len=ctx, horizon=self.horizon,
            patch_len=self.patch_len, stride=self.stride,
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
