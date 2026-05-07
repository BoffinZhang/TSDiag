"""TimesNet adapter for TSDiag.

Faithful to the TSLib reference implementation (Wu et al. 2023):
  - predict_linear: temporal expansion seq_len → pred_len + seq_len
  - Inception_Block_V1: d_model → d_ff (6 multi-scale Conv2d) → d_model
  - FFT amplitude-weighted softmax aggregation (not simple mean)
  - Per-timestep output projection Linear(d_model, C) — no flattened head
  - Instance normalization / de-normalization (RevIN-style)

Key fix over previous version:
  Old: head = Linear(ctx * d_model, horizon * C)  — O(T·D·H) params, 82 min/cell
  New: out_layer = Linear(d_model, C) per time step — O(D·C) params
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
# Helpers
# ---------------------------------------------------------------------------

def _fft_for_period(x: "torch.Tensor", k: int = 3):
    """Find top-k dominant periods via FFT amplitude spectrum.

    Returns
    -------
    period_list : np.ndarray shape (k,)  — integer periods
    period_weight : Tensor shape (B, k)  — per-batch amplitudes at top freqs
    """
    B, T, D = x.shape
    xf = torch.fft.rfft(x, dim=1)                        # (B, T//2+1, D)
    amp = xf.abs().mean(dim=0).mean(dim=-1)               # (T//2+1,)
    amp[0] = 0                                            # exclude DC
    k_real = min(k, amp.shape[0] - 1)
    _, top_idx = torch.topk(amp[1:], k_real)              # 0-indexed into amp[1:]
    top_idx_1 = (top_idx + 1).detach().cpu().numpy()      # 1-indexed frequency
    period_list = np.maximum(T // top_idx_1, 1).astype(int)
    weights = xf.abs().mean(dim=-1)[:, top_idx + 1]       # (B, k)
    return period_list, weights


# ---------------------------------------------------------------------------
# Inception_Block_V1  (matches TSLib layers/Conv_Blocks.py)
# ---------------------------------------------------------------------------

class _Inception_Block_V1(nn.Module if _TORCH_AVAILABLE else object):
    """num_kernels Conv2d layers with kernel sizes 1, 3, 5, …, 2k-1.
    Output = mean over all kernel outputs. Kaiming-normal init.
    """

    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6):
        super().__init__()
        self.kernels = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
            for i in range(num_kernels)
        ])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.stack([k(x) for k in self.kernels], dim=-1).mean(-1)


# ---------------------------------------------------------------------------
# TimesBlock  (matches TSLib models/TimesNet.py TimesBlock)
# ---------------------------------------------------------------------------

class _TimesBlock(nn.Module if _TORCH_AVAILABLE else object):
    """Single TimesNet layer: FFT → period-wise 2D conv → weighted aggregation."""

    def __init__(self, seq_len: int, pred_len: int, top_k: int,
                 d_model: int, d_ff: int, num_kernels: int = 6):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.k = top_k
        # d_model → d_ff → d_model  (like an FFN inside each block)
        self.conv = nn.Sequential(
            _Inception_Block_V1(d_model, d_ff, num_kernels),
            nn.GELU(),
            _Inception_Block_V1(d_ff, d_model, num_kernels),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, T_work, d_model)  where T_work = seq_len + pred_len"""
        B, T, D = x.shape
        T_work = self.seq_len + self.pred_len
        period_list, period_weight = _fft_for_period(x, self.k)

        res = []
        for period in period_list:
            period = max(int(period), 1)
            # Pad length to a multiple of period
            if T_work % period != 0:
                length = ((T_work // period) + 1) * period
                pad_len = length - T
                padding = torch.zeros(B, pad_len, D, device=x.device, dtype=x.dtype)
                out = torch.cat([x, padding], dim=1)      # (B, length, D)
            else:
                length = T_work
                out = x                                   # (B, T, D)

            # 1D → 2D:  (B, D, length//period, period)
            H_2d = length // period
            out = out.reshape(B, H_2d, period, D)
            out = out.permute(0, 3, 1, 2).contiguous()   # (B, D, H_2d, period)

            # 2D Inception convolution
            out = self.conv(out)                          # (B, D, H_2d, period)

            # 2D → 1D
            out = out.permute(0, 2, 3, 1).contiguous()   # (B, H_2d, period, D)
            out = out.reshape(B, length, D)[:, :T, :]    # (B, T, D)
            res.append(out.unsqueeze(-1))                 # (B, T, D, 1)

        res = torch.cat(res, dim=-1)                      # (B, T, D, k)

        # Amplitude-weighted softmax aggregation
        pw = F.softmax(period_weight, dim=1)              # (B, k)
        pw = pw.unsqueeze(1).unsqueeze(1).expand_as(res)  # (B, T, D, k)
        out = (res * pw).sum(dim=-1)                      # (B, T, D)

        return out + x                                    # residual


# ---------------------------------------------------------------------------
# Full TimesNet model
# ---------------------------------------------------------------------------

class _TimesNetModel(nn.Module if _TORCH_AVAILABLE else object):
    """Full TimesNet following TSLib architecture."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 d_model: int = 64, d_ff: int = 64,
                 top_k: int = 3, n_layers: int = 2, num_kernels: int = 6):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Token embedding: Conv1d(C, d_model, k=3, circular pad)
        self.token_conv = nn.Conv1d(C, d_model, kernel_size=3,
                                    padding=1, padding_mode="circular", bias=False)

        # Temporal expansion: seq_len → pred_len + seq_len  (on time dim)
        self.predict_linear = nn.Linear(seq_len, pred_len + seq_len)

        # TimesBlocks + LayerNorm
        self.blocks = nn.ModuleList([
            _TimesBlock(seq_len, pred_len, top_k, d_model, d_ff, num_kernels)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        # Per-timestep output projection (TINY: D → C only)
        self.out_layer = nn.Linear(d_model, C)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, seq_len, C) → (B, pred_len, C)"""
        # Instance normalization
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        # Token embedding: (B, T, C) → Conv1d on C → (B, T, d_model)
        h = self.token_conv(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, d_model)

        # Temporal expansion: (B, T, d_model) → (B, T+H, d_model)
        h = self.predict_linear(h.permute(0, 2, 1)).permute(0, 2, 1)

        # TimesBlocks
        for block, norm in zip(self.blocks, self.norms):
            h = norm(block(h))

        # Per-timestep projection → slice last pred_len steps
        out = self.out_layer(h)[:, -self.pred_len:, :]    # (B, pred_len, C)

        # De-normalize
        out = out * stdev + means
        return out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TimesNetModel(ForecastModel):
    """TimesNet adapter for TSDiag (TSLib-faithful implementation).

    Parameters
    ----------
    horizon : int
    d_model : int       Embedding dimension (default 64).
    d_ff : int          Inner dimension of Inception FFN (default 64).
    top_k : int         Number of top FFT periods (default 3).
    num_kernels : int   Number of Inception Conv2d branches (default 6).
    n_layers : int      Number of TimesBlocks (default 2).
    epochs, lr, batch_size, device : standard training args.
    """

    name = "TimesNet"

    def __init__(
        self,
        horizon: int,
        d_model: int = 16,      # SynTSBench Table 18
        d_ff: int = 32,         # SynTSBench Table 18
        top_k: int = 5,         # SynTSBench Table 18
        num_kernels: int = 6,
        n_layers: int = 2,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for TimesNetModel")
        self.horizon = horizon
        self.d_model = d_model
        self.d_ff = d_ff
        self.top_k = top_k
        self.num_kernels = num_kernels
        self.n_layers = n_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TimesNetModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _TimesNetModel(
            seq_len=ctx, pred_len=self.horizon, C=C,
            d_model=self.d_model, d_ff=self.d_ff,
            top_k=self.top_k, n_layers=self.n_layers, num_kernels=self.num_kernels,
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
                loss = loss_fn(net(xb), yb)
                loss.backward()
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
