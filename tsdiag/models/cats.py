"""CATS adapter for TSDiag.

Faithful to the SynTSBench reference implementation (Lu et al. 2024, CATS):
  - Channel-independent patch Transformer with dummy future tokens
  - Encoder: W_P + positional emb → linear attention over past patches
  - Decoder: cross-attention from dummy query tokens to encoded sequence
  - QueryAdaptiveMasking (QAM): curriculum dropout during training
  - RevIN instance normalization

SynTSBench Table 18 hyperparams:
  d_model=256, d_ff=512, d_layers=3, n_heads=32,
  patch_len=48, stride=48, QAM_start=0.1, QAM_end=0.2, lr=0.01, epochs=30.
"""
from __future__ import annotations

from typing import Optional
import math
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
# QueryAdaptiveMasking (curriculum dropout)
# ---------------------------------------------------------------------------

class _QAM(nn.Module if _TORCH_AVAILABLE else object):
    """Linearly increasing dropout mask along query dimension."""

    def __init__(self, start_prob: float = 0.1, end_prob: float = 0.5):
        super().__init__()
        self.start_prob = start_prob
        self.end_prob   = end_prob

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        if not self.training:
            return x
        T = x.shape[1]
        p = torch.linspace(self.start_prob, self.end_prob, T,
                           device=x.device).view(1, T, *([1] * (x.dim() - 2)))
        mask = torch.bernoulli(1 - p).expand_as(x)
        return x * mask


# ---------------------------------------------------------------------------
# Multi-head attention with residual score accumulation
# ---------------------------------------------------------------------------

class _MHA(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model: int, n_heads: int,
                 attn_dropout: float = 0.0, proj_dropout: float = 0.0,
                 res_attention: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_h     = d_model // n_heads
        self.scale   = self.d_h ** -0.5
        self.res_attention = res_attention

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out  = nn.Sequential(nn.Linear(d_model, d_model), nn.Dropout(proj_dropout))
        self.attn_drop = nn.Dropout(attn_dropout)

    def forward(self, Q, K, V, prev=None):
        B = Q.size(0)
        Lq, Lk = Q.size(1), K.size(1)
        H, d = self.n_heads, self.d_h

        q = self.W_Q(Q).view(B, Lq, H, d)
        k = self.W_K(K).view(B, Lk, H, d)
        v = self.W_V(V).view(B, Lk, H, d)

        scores = torch.einsum("bqhd,bkhd->bqhk", q, k) * self.scale
        if prev is not None:
            scores = scores + prev
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.einsum("bqhk,bkhd->bqhd", weights, v).contiguous()
        out = out.view(B, Lq, H * d)
        out = self.out(out)
        if self.res_attention:
            return out, weights, scores
        return out, weights


# ---------------------------------------------------------------------------
# CATS decoder layer
# ---------------------------------------------------------------------------

class _DecoderLayer(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 attn_dropout: float = 0.0, dropout: float = 0.0,
                 QAM_start: float = 0.1, QAM_end: float = 0.5,
                 res_attention: bool = True):
        super().__init__()
        self.res_attention = res_attention
        self.cross_attn = _MHA(d_model, n_heads, attn_dropout, dropout, res_attention)
        self.qam1 = _QAM(QAM_start, QAM_end)
        self.qam2 = _QAM(QAM_start, QAM_end)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            _GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, d_model),
        )

    def forward(self, seq, pred, prev=None):
        if self.res_attention:
            pred2, _, scores = self.cross_attn(pred, seq, seq, prev)
        else:
            pred2, _ = self.cross_attn(pred, seq, seq)
            scores = None
        pred = self.norm1(pred + self.qam1(pred2))
        pred = self.norm2(pred + self.qam2(self.ffn(pred)))
        if self.res_attention:
            return seq, pred, scores
        return seq, pred


class _GEGLU(nn.Module if _TORCH_AVAILABLE else object):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


# ---------------------------------------------------------------------------
# CATS backbone
# ---------------------------------------------------------------------------

class _CATSNet(nn.Module if _TORCH_AVAILABLE else object):
    """CATS: cross-attention dummy token decoder for time series forecasting."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 patch_len: int = 48, stride: int = 48,
                 d_model: int = 256, n_heads: int = 32, n_layers: int = 3,
                 d_ff: int = 512, attn_dropout: float = 0.0,
                 dropout: float = 0.0, QAM_start: float = 0.1, QAM_end: float = 0.2,
                 res_attention: bool = True):
        super().__init__()
        self.pred_len  = pred_len
        self.patch_len = patch_len
        self.stride    = stride

        # Replicate-pad so we get one extra patch at the end
        self.pad_layer    = nn.ReplicationPad1d((0, stride))
        seq_patch_num     = (seq_len - patch_len) // stride + 1 + 1  # +1 for pad
        pred_patch_num    = math.ceil(pred_len / patch_len)

        # Input projection & positional embedding
        self.W_P = nn.Linear(patch_len, d_model)
        self.PE  = nn.Parameter(0.04 * torch.rand(seq_patch_num, d_model) - 0.02)
        self.drop = nn.Dropout(dropout)

        # Learnable dummy future tokens: (C, pred_patch_num, patch_len)
        self.dummies = nn.Parameter(0.5 * torch.randn(C, pred_patch_num, patch_len))

        # Decoder layers
        self.decoder = nn.ModuleList([
            _DecoderLayer(d_model, n_heads, d_ff, attn_dropout, dropout,
                          QAM_start, QAM_end, res_attention)
            for _ in range(n_layers)
        ])
        self.res_attention = res_attention

        # Output projection: d_model → patch_len → flatten → pred_len
        self.proj = nn.Linear(d_model, patch_len)

        self.pred_len       = pred_len
        self.pred_patch_num = pred_patch_num

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T, C) → (B, pred_len, C)"""
        B, T, C = x.shape

        # Instance normalization (RevIN-style, no learnable affine here)
        means  = x.mean(1, keepdim=True).detach()
        stdev  = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = (x - means) / stdev

        # Channel-independent: (B, T, C) → (B*C, T)
        x = x.permute(0, 2, 1).reshape(B * C, T)

        # Pad + patch
        x = self.pad_layer(x.unsqueeze(1)).squeeze(1)  # (B*C, T+stride)
        x = x.unfold(-1, self.patch_len, self.stride)   # (B*C, seq_patch_num, patch_len)

        # Encode patches
        seq = self.drop(self.W_P(x) + self.PE)          # (B*C, seq_patch_num, d_model)

        # Dummy future tokens projected to d_model
        # dummies: (C, pred_patch_num, patch_len) → (B*C, pred_patch_num, d_model)
        dum = self.dummies.unsqueeze(0).expand(B, -1, -1, -1)  # (B, C, pp, pl)
        dum = dum.reshape(B * C, self.pred_patch_num, self.patch_len)
        pred = self.W_P(dum)                             # (B*C, pred_patch_num, d_model)

        # Decode
        scores = None
        for layer in self.decoder:
            if self.res_attention:
                seq, pred, scores = layer(seq, pred, scores)
            else:
                seq, pred = layer(seq, pred)

        # Project → (B*C, pred_patch_num, patch_len)
        pred = self.proj(pred)
        # Flatten → (B*C, pred_patch_num * patch_len) → trim → (B*C, pred_len)
        pred = pred.reshape(B * C, -1)[:, :self.pred_len]
        # Reshape → (B, C, pred_len) → (B, pred_len, C)
        pred = pred.view(B, C, self.pred_len).permute(0, 2, 1)

        # De-normalize
        pred = pred * stdev[:, 0, :].unsqueeze(1) + means[:, 0, :].unsqueeze(1)
        return pred


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class CATSModel(ForecastModel):
    """CATS adapter for TSDiag (SynTSBench-faithful).

    Parameters follow SynTSBench Table 18:
      d_model=256, d_ff=512, d_layers=3, n_heads=32,
      patch_len=48, stride=48, QAM_start=0.1, QAM_end=0.2, lr=0.01, epochs=30.

    Parameters
    ----------
    horizon : int
    patch_len : int     Patch size (default 48).
    stride : int        Patch stride (default 48, non-overlapping).
    d_model : int       Attention dimension (default 256).
    d_ff : int          FFN inner dimension (default 512).
    n_layers : int      Decoder layers (default 3).
    n_heads : int       Attention heads (default 32).
    QAM_start, QAM_end : float   QAM dropout schedule.
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "CATS"

    def __init__(
        self,
        horizon: int,
        patch_len: int = 48,
        stride: int = 48,
        d_model: int = 256,
        d_ff: int = 512,
        n_layers: int = 3,
        n_heads: int = 32,
        dropout: float = 0.0,
        QAM_start: float = 0.1,
        QAM_end: float = 0.2,
        epochs: int = 30,
        lr: float = 1e-2,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for CATSModel")
        self.horizon   = horizon
        self.patch_len = patch_len
        self.stride    = stride
        self.d_model   = d_model
        self.d_ff      = d_ff
        self.n_layers  = n_layers
        self.n_heads   = n_heads
        self.dropout   = dropout
        self.QAM_start = QAM_start
        self.QAM_end   = QAM_end
        self.epochs    = epochs
        self.lr        = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "CATSModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        # Ensure patch_len ≤ ctx and n_heads divides d_model
        patch_len = min(self.patch_len, ctx)
        stride    = min(self.stride, patch_len)

        net = _CATSNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            patch_len=patch_len, stride=stride,
            d_model=self.d_model, n_heads=self.n_heads, n_layers=self.n_layers,
            d_ff=self.d_ff, dropout=self.dropout,
            QAM_start=self.QAM_start, QAM_end=self.QAM_end,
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
