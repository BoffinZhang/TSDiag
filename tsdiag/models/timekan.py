"""TimeKAN adapter for TSDiag.

Faithful to the SynTSBench reference implementation (Huang et al. 2025, TimeKAN):
  - Multi-scale avg-pool decomposition (same structure as TimeMixer)
  - M_KAN blocks: ChebyKAN channel mixer + depthwise Conv1d
  - FrequencyDecomp (inter-scale residual subtraction) and
    FrequencyMixing (inter-scale interpolation + mixing)
  - Normalize (RevIN-style, affine=True) per scale
  - Final predict_layer: Linear(seq_len, pred_len) on finest scale

Key components inlined (no external layer dependencies):
  - ChebyKANLinear: Chebyshev polynomial KAN layer
  - FrequencyDecomp / FrequencyMixing / M_KAN

SynTSBench Table 18 hyperparams:
  d_model=16, d_ff=32, e_layers=2, begin_order=0,
  down_sampling_layers=2, down_sampling_window=2, lr=0.01, epochs=30.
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
# ChebyKANLinear  (inlined from SynTSBench/layers/ChebyKANLayer.py)
# ---------------------------------------------------------------------------

class _ChebyKANLinear(nn.Module if _TORCH_AVAILABLE else object):
    """Chebyshev polynomial KAN linear layer."""

    def __init__(self, input_dim: int, output_dim: int, degree: int):
        super().__init__()
        self.degree = degree
        self.cheby_coeffs = nn.Parameter(
            torch.empty(input_dim, output_dim, degree + 1)
        )
        nn.init.normal_(self.cheby_coeffs, mean=0.0,
                        std=1.0 / (input_dim * (degree + 1)))
        self.register_buffer("arange", torch.arange(0, degree + 1, dtype=torch.float32))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (B*N, C_in)
        B, C = x.shape
        # Chebyshev basis: tanh→acos→cos
        x_exp = x.unsqueeze(-1).expand(-1, -1, self.degree + 1)
        x_cheby = torch.cos(torch.acos(torch.tanh(torch.tanh(x_exp))) * self.arange)
        y = torch.einsum("bid,iod->bo", x_cheby, self.cheby_coeffs)
        return y.view(-1, self.cheby_coeffs.shape[1])


# ---------------------------------------------------------------------------
# Basic Conv (depthwise conv1d, no act)
# ---------------------------------------------------------------------------

class _BasicConv(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size,
                              padding=kernel_size // 2, groups=groups, bias=False)

    def forward(self, x):   # (B, T, D)
        return self.conv(x.transpose(-1, -2)).transpose(-1, -2)


# ---------------------------------------------------------------------------
# M_KAN block
# ---------------------------------------------------------------------------

class _MKAN(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model: int, order: int):
        super().__init__()
        # Channel mixer using ChebyKAN
        self.channel_mixer = nn.Sequential(
            _ChebyKANLinearWrapper(d_model, d_model, order)
        )
        # Depthwise conv1d
        self.conv = _BasicConv(d_model, d_model, kernel_size=3, groups=d_model)

    def forward(self, x):   # (B, T, D)
        return self.channel_mixer(x) + self.conv(x)


class _ChebyKANLinearWrapper(nn.Module if _TORCH_AVAILABLE else object):
    """Wraps ChebyKANLinear to handle (B, N, D) tensors."""
    def __init__(self, in_f: int, out_f: int, degree: int):
        super().__init__()
        self.fc = _ChebyKANLinear(in_f, out_f, degree)

    def forward(self, x):   # (B, N, D)
        B, N, D = x.shape
        return self.fc(x.reshape(B * N, D)).reshape(B, N, -1)


# ---------------------------------------------------------------------------
# FrequencyDecomp: inter-scale residual subtraction (bottom-up)
# ---------------------------------------------------------------------------

class _FrequencyDecomp(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, seq_len: int, down_sampling_layers: int,
                 down_sampling_window: int):
        super().__init__()
        self.seq_len = seq_len
        self.down_sampling_layers  = down_sampling_layers
        self.down_sampling_window  = down_sampling_window

    @staticmethod
    def _freq_interp(x: "torch.Tensor", src_len: int, tgt_len: int):
        """FFT-based upsampling: (B, D, src_len) → (B, D, tgt_len)"""
        ratio = src_len / tgt_len
        xf = torch.fft.rfft(x, dim=2)
        out_f = torch.zeros(x.shape[0], x.shape[1], tgt_len // 2 + 1,
                            dtype=xf.dtype, device=xf.device)
        out_f[:, :, :src_len // 2 + 1] = xf
        return torch.fft.irfft(out_f, dim=2) * ratio

    def forward(self, level_list: list) -> list:
        """level_list: finest-first (B, T_i, D)."""
        rev = level_list[::-1]            # coarsest first
        out_low  = rev[0]
        out_high = rev[1]
        result = [out_low]
        L = self.down_sampling_layers
        for i in range(len(rev) - 1):
            src = self.seq_len // (self.down_sampling_window ** (L - i))
            tgt = self.seq_len // (self.down_sampling_window ** (L - i - 1))
            up = self._freq_interp(out_low.transpose(1, 2), src, tgt).transpose(1, 2)
            result.append(out_high - up)
            out_low = out_high
            if i + 2 <= len(rev) - 1:
                out_high = rev[i + 2]
        return result[::-1]               # finest first


# ---------------------------------------------------------------------------
# FrequencyMixing: inter-scale upsampling + residual add (bottom-up)
# ---------------------------------------------------------------------------

class _FrequencyMixing(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, seq_len: int, down_sampling_layers: int,
                 down_sampling_window: int, d_model: int, begin_order: int):
        super().__init__()
        self.seq_len = seq_len
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window
        L = down_sampling_layers
        # Coarsest block (order = begin_order)
        coarsest_len = seq_len // (down_sampling_window ** L)
        self.front_block = _MKAN(d_model, order=begin_order)
        # Finer blocks
        self.front_blocks = nn.ModuleList([
            _MKAN(d_model, order=begin_order + i + 1)
            for i in range(L)
        ])

    @staticmethod
    def _freq_interp(x, src_len, tgt_len):
        ratio = src_len / tgt_len
        xf = torch.fft.rfft(x, dim=2)
        out_f = torch.zeros(x.shape[0], x.shape[1], tgt_len // 2 + 1,
                            dtype=xf.dtype, device=xf.device)
        out_f[:, :, :src_len // 2 + 1] = xf
        return torch.fft.irfft(out_f, dim=2) * ratio

    def forward(self, level_list: list) -> list:
        """level_list: finest-first."""
        rev = level_list[::-1]            # coarsest first
        out_low  = self.front_block(rev[0])
        out_high = rev[1]
        result = [out_low]
        L = self.down_sampling_layers
        for i in range(len(rev) - 1):
            out_high = self.front_blocks[i](out_high)
            src = self.seq_len // (self.down_sampling_window ** (L - i))
            tgt = self.seq_len // (self.down_sampling_window ** (L - i - 1))
            up = self._freq_interp(out_low.transpose(1, 2), src, tgt).transpose(1, 2)
            out_high = out_high + up
            out_low = out_high
            if i + 2 <= len(rev) - 1:
                out_high = rev[i + 2]
            result.append(out_low)
        return result[::-1]               # finest first


# ---------------------------------------------------------------------------
# Normalize (RevIN with optional non_norm)
# ---------------------------------------------------------------------------

class _Normalize(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, num_features: int, affine: bool = True, eps: float = 1e-5):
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
# Full TimeKAN network
# ---------------------------------------------------------------------------

class _TimeKANNet(nn.Module if _TORCH_AVAILABLE else object):
    """TimeKAN: multi-scale FrequencyDecomp + FrequencyMixing with ChebyKAN."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 d_model: int = 16, e_layers: int = 2,
                 down_sampling_layers: int = 2, down_sampling_window: int = 2,
                 begin_order: int = 0):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.C = C
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window

        # Per-scale Normalize layers (finest first: 0..L)
        self.normalize_layers = nn.ModuleList([
            _Normalize(C, affine=True)
            for _ in range(down_sampling_layers + 1)
        ])

        # Token embedding per scale (channel-independent: C=1 → d_model)
        self.enc_embedding = nn.Linear(1, d_model)

        # e_layers pairs of (FrequencyDecomp, FrequencyMixing)
        self.res_blocks = nn.ModuleList([
            _FrequencyDecomp(seq_len, down_sampling_layers, down_sampling_window)
            for _ in range(e_layers)
        ])
        self.add_blocks = nn.ModuleList([
            _FrequencyMixing(seq_len, down_sampling_layers, down_sampling_window,
                             d_model, begin_order)
            for _ in range(e_layers)
        ])
        self.e_layers = e_layers

        # Output projection and prediction head
        self.projection_layer = nn.Linear(d_model, 1, bias=True)
        self.predict_layer    = nn.Linear(seq_len, pred_len)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, seq_len, C) → (B, pred_len, C)"""
        B, T, C = x.shape
        w = self.down_sampling_window

        # Build multi-scale inputs (finest first)
        scales = [x]
        xi = x
        for _ in range(self.down_sampling_layers):
            xi = F.avg_pool1d(xi.permute(0, 2, 1), kernel_size=w,
                              stride=w).permute(0, 2, 1)
            scales.append(xi)

        # Normalize + channel-independent embed (B, T_i, C) → (B*C, T_i, d_model)
        enc_out_list = []
        for i, xi in enumerate(scales):
            Bi, Ti, Ci = xi.shape
            xi_n = self.normalize_layers[i].norm(xi)
            # channel-independent: (B, T_i, C) → (B*C, T_i, 1) → embed → (B*C, T_i, d_model)
            xi_n = xi_n.permute(0, 2, 1).reshape(B * C, Ti, 1)
            enc_out_list.append(self.enc_embedding(xi_n))

        # e_layers of FrequencyDecomp + FrequencyMixing
        for i in range(self.e_layers):
            enc_out_list = self.res_blocks[i](enc_out_list)
            enc_out_list = self.add_blocks[i](enc_out_list)

        # Use finest scale (index 0): (B*C, seq_len, d_model)
        dec_out = enc_out_list[0]

        # Predict: linear on time axis → (B*C, pred_len, d_model)
        dec_out = self.predict_layer(dec_out.permute(0, 2, 1)).permute(0, 2, 1)

        # Project d_model → 1: (B*C, pred_len, 1) → (B, C, pred_len) → (B, pred_len, C)
        dec_out = self.projection_layer(dec_out).reshape(B, C, self.pred_len).permute(0, 2, 1)

        # De-normalize using finest scale stats
        dec_out = self.normalize_layers[0].denorm(dec_out)
        return dec_out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TimeKANModel(ForecastModel):
    """TimeKAN adapter for TSDiag (SynTSBench-faithful).

    Parameters follow SynTSBench Table 18:
      d_model=16, d_ff=32 (unused, kept for API consistency),
      e_layers=2, begin_order=0, down_sampling_layers=2,
      down_sampling_window=2, lr=0.01, epochs=30.

    Parameters
    ----------
    horizon : int
    d_model : int               KAN embedding dimension (default 16).
    e_layers : int              Number of decomp+mixing layers (default 2).
    down_sampling_layers : int  Number of pooling scales (default 2).
    down_sampling_window : int  Pool stride per scale (default 2).
    begin_order : int           Starting Chebyshev polynomial order (default 0).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "TimeKAN"

    def __init__(
        self,
        horizon: int,
        d_model: int = 16,
        e_layers: int = 2,
        down_sampling_layers: int = 2,
        down_sampling_window: int = 2,
        begin_order: int = 0,
        epochs: int = 30,
        lr: float = 1e-2,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for TimeKANModel")
        self.horizon              = horizon
        self.d_model              = d_model
        self.e_layers             = e_layers
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window
        self.begin_order          = begin_order
        self.epochs               = epochs
        self.lr                   = lr
        self.batch_size           = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TimeKANModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _TimeKANNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            d_model=self.d_model, e_layers=self.e_layers,
            down_sampling_layers=self.down_sampling_layers,
            down_sampling_window=self.down_sampling_window,
            begin_order=self.begin_order,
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
