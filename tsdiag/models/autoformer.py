"""Autoformer adapter for TSDiag.

Faithful to the TSLib reference implementation (Wu et al. 2021, Autoformer):
  - AutoCorrelation mechanism: FFT cross-correlation → top-k time-delay aggregation
  - Progressive series decomposition in encoder/decoder layers (moving average)
  - Encoder-decoder architecture with label_len overlap
  - Instance normalization / de-normalization (RevIN-style)

SynTSBench Table 18 hyperparams:
  d_model=512, d_ff=2048, e_layers=2, d_layers=1, n_heads=8,
  moving_avg=25, lr=0.001, epochs=30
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
# Series decomposition
# ---------------------------------------------------------------------------

class _MovingAvg(nn.Module if _TORCH_AVAILABLE else object):
    """Moving average with symmetric replication padding."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (B, T, C)
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end   = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class _SeriesDecomp(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = _MovingAvg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


# ---------------------------------------------------------------------------
# AutoCorrelation
# ---------------------------------------------------------------------------

class _AutoCorrelation(nn.Module if _TORCH_AVAILABLE else object):
    """AutoCorrelation: FFT cross-correlation + top-k time-delay aggregation."""

    def __init__(self, factor: int = 1, dropout: float = 0.1):
        super().__init__()
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

    def _time_delay_agg(self, values: "torch.Tensor", corr: "torch.Tensor") -> "torch.Tensor":
        # values: (B, H, E, L)  corr: (B, H, E, L)
        head, channel, length = values.shape[1], values.shape[2], values.shape[3]
        top_k = max(1, int(self.factor * math.log(length)))
        mean_val = corr.mean(dim=1).mean(dim=1)  # (B, L)
        if self.training:
            # batch-shared top-k
            index = torch.topk(mean_val.mean(dim=0), top_k, dim=-1)[1]   # (k,)
            weights = torch.stack([mean_val[:, index[i]] for i in range(top_k)], dim=-1)
            tmp_corr = torch.softmax(weights, dim=-1)   # (B, k)
            delays_agg = torch.zeros_like(values)
            for i in range(top_k):
                pattern = torch.roll(values, -int(index[i]), -1)
                delays_agg += pattern * tmp_corr[:, i].view(-1, 1, 1, 1)
        else:
            weights, delay = torch.topk(mean_val, top_k, dim=-1)   # (B, k)
            tmp_corr = torch.softmax(weights, dim=-1)
            init_idx = torch.arange(length, device=values.device).view(1, 1, 1, -1).expand_as(values)
            tmp_values = values.repeat(1, 1, 1, 2)
            delays_agg = torch.zeros_like(values)
            for i in range(top_k):
                idx = (init_idx + delay[:, i].view(-1, 1, 1, 1)) % (2 * length)
                pattern = torch.gather(tmp_values, dim=-1, index=idx)
                delays_agg += pattern * tmp_corr[:, i].view(-1, 1, 1, 1)
        return delays_agg

    def forward(self, q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor"):
        """q,k,v: (B, L, H, E)"""
        B, L, H, E = q.shape
        _, S, _, D = v.shape
        if L > S:
            zeros = torch.zeros(B, L - S, H, D, device=q.device)
            v = torch.cat([v, zeros], dim=1)
            k = torch.cat([k, zeros], dim=1)
        else:
            v = v[:, :L, :, :]
            k = k[:, :L, :, :]

        # FFT cross-correlation
        q_f = torch.fft.rfft(q.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_f = torch.fft.rfft(k.permute(0, 2, 3, 1).contiguous(), dim=-1)
        corr = torch.fft.irfft(q_f * torch.conj(k_f), dim=-1)   # (B, H, E, L)

        V = self._time_delay_agg(v.permute(0, 2, 3, 1).contiguous(), corr)
        V = V.permute(0, 3, 1, 2).contiguous()   # (B, L, H, E)
        return V.reshape(B, L, -1)


class _AutoCorrelationLayer(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model: int, n_heads: int, factor: int = 1, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_head * n_heads)
        self.k_proj = nn.Linear(d_model, d_head * n_heads)
        self.v_proj = nn.Linear(d_model, d_head * n_heads)
        self.out_proj = nn.Linear(d_head * n_heads, d_model)
        self.attn = _AutoCorrelation(factor=factor, dropout=dropout)

    def forward(self, q, k, v):
        B, L, _ = q.shape
        H = self.n_heads
        q = self.q_proj(q).view(B, L, H, -1)
        k = self.k_proj(k).view(B, k.shape[1], H, -1)
        v = self.v_proj(v).view(B, v.shape[1], H, -1)
        out = self.attn(q, k, v)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Token embedding (Conv1d, no positional or temporal marks)
# ---------------------------------------------------------------------------

class _TokenEmbed(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1,
                              padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):   # (B, T, C) → (B, T, d_model)
        return self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)


# ---------------------------------------------------------------------------
# Encoder / Decoder layers
# ---------------------------------------------------------------------------

class _my_LayerNorm(nn.Module if _TORCH_AVAILABLE else object):
    """Seasonal LayerNorm: removes temporal mean after LN."""
    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        x_hat = self.ln(x)
        bias = x_hat.mean(dim=1, keepdim=True).expand_as(x_hat)
        return x_hat - bias


class _EncoderLayer(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model, n_heads, d_ff, moving_avg, factor, dropout, activation="gelu"):
        super().__init__()
        self.attn = _AutoCorrelationLayer(d_model, n_heads, factor, dropout)
        self.decomp1 = _SeriesDecomp(moving_avg)
        self.decomp2 = _SeriesDecomp(moving_avg)
        self.ff1 = nn.Conv1d(d_model, d_ff, 1, bias=False)
        self.ff2 = nn.Conv1d(d_ff, d_model, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.act = F.gelu if activation == "gelu" else F.relu

    def forward(self, x):
        new_x = self.attn(x, x, x)
        x, _ = self.decomp1(x + self.dropout(new_x))
        y = x
        y = self.dropout(self.act(self.ff1(y.transpose(-1, 1))))
        y = self.dropout(self.ff2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res


class _DecoderLayer(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, d_model, n_heads, c_out, d_ff, moving_avg, factor, dropout, activation="gelu"):
        super().__init__()
        self.self_attn  = _AutoCorrelationLayer(d_model, n_heads, factor, dropout)
        self.cross_attn = _AutoCorrelationLayer(d_model, n_heads, factor, dropout)
        self.decomp1 = _SeriesDecomp(moving_avg)
        self.decomp2 = _SeriesDecomp(moving_avg)
        self.decomp3 = _SeriesDecomp(moving_avg)
        self.ff1 = nn.Conv1d(d_model, d_ff, 1, bias=False)
        self.ff2 = nn.Conv1d(d_ff, d_model, 1, bias=False)
        # trend projection (circular conv matches TSLib)
        self.trend_proj = nn.Conv1d(d_model, c_out, 3, padding=1,
                                    padding_mode="circular", bias=False)
        self.dropout = nn.Dropout(dropout)
        self.act = F.gelu if activation == "gelu" else F.relu

    def forward(self, x, cross):
        x, trend1 = self.decomp1(x + self.dropout(self.self_attn(x, x, x)))
        x, trend2 = self.decomp2(x + self.dropout(self.cross_attn(x, cross, cross)))
        y = x
        y = self.dropout(self.act(self.ff1(y.transpose(-1, 1))))
        y = self.dropout(self.ff2(y).transpose(-1, 1))
        x, trend3 = self.decomp3(x + y)
        trend = trend1 + trend2 + trend3
        trend = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return x, trend


# ---------------------------------------------------------------------------
# Full Autoformer network
# ---------------------------------------------------------------------------

class _AutoformerNet(nn.Module if _TORCH_AVAILABLE else object):
    def __init__(self, seq_len: int, label_len: int, pred_len: int, C: int,
                 d_model: int = 512, n_heads: int = 8, e_layers: int = 2,
                 d_layers: int = 1, d_ff: int = 2048, moving_avg: int = 25,
                 factor: int = 1, dropout: float = 0.05):
        super().__init__()
        self.pred_len  = pred_len
        self.label_len = label_len

        self.enc_embed = _TokenEmbed(C, d_model)
        self.dec_embed = _TokenEmbed(C, d_model)

        self.encoder = nn.ModuleList([
            _EncoderLayer(d_model, n_heads, d_ff, moving_avg, factor, dropout)
            for _ in range(e_layers)
        ])
        self.enc_norm = _my_LayerNorm(d_model)

        self.decoder = nn.ModuleList([
            _DecoderLayer(d_model, n_heads, C, d_ff, moving_avg, factor, dropout)
            for _ in range(d_layers)
        ])
        self.dec_norm = _my_LayerNorm(d_model)
        self.projection = nn.Linear(d_model, C, bias=True)

    def forward(self, x_enc: "torch.Tensor") -> "torch.Tensor":
        """x_enc: (B, seq_len, C) → (B, pred_len, C)"""
        B, T, C = x_enc.shape

        # Instance normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_enc = x_enc / stdev

        # Decoder init: trend = mean, seasonal = 0
        trend_init = means.expand(B, self.label_len + self.pred_len, C)
        seasonal_init = torch.cat([
            x_enc[:, -self.label_len:, :],
            torch.zeros(B, self.pred_len, C, device=x_enc.device),
        ], dim=1)

        # Encode
        enc_out = self.enc_embed(x_enc)
        for layer in self.encoder:
            enc_out = layer(enc_out)
        enc_out = self.enc_norm(enc_out)

        # Decode
        dec_out = self.dec_embed(seasonal_init)
        trend = trend_init
        for layer in self.decoder:
            dec_out, residual_trend = layer(dec_out, enc_out)
            trend = trend + residual_trend
        dec_out = self.dec_norm(dec_out)
        seasonal_part = self.projection(dec_out)          # (B, L+H, C)
        dec_out = seasonal_part + trend                   # (B, L+H, C)
        dec_out = dec_out[:, -self.pred_len:, :]          # (B, H, C)

        # De-normalize
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1) + means[:, 0, :].unsqueeze(1)
        return dec_out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class AutoformerModel(ForecastModel):
    """Autoformer adapter for TSDiag (TSLib-faithful).

    Parameters follow SynTSBench Table 18:
      d_model=512, d_ff=2048, e_layers=2, d_layers=1, n_heads=8,
      moving_avg=25, lr=0.001, epochs=30.

    Parameters
    ----------
    horizon : int
    label_len : int     Decoder overlap length (default 10, as in SynTSBench).
    d_model, d_ff, e_layers, d_layers, n_heads, moving_avg : architecture.
    epochs, lr, batch_size, device : training.
    """

    name = "Autoformer"

    def __init__(
        self,
        horizon: int,
        label_len: int = 10,
        d_model: int = 512,
        d_ff: int = 2048,
        e_layers: int = 2,
        d_layers: int = 1,
        n_heads: int = 8,
        moving_avg: int = 25,
        factor: int = 1,
        dropout: float = 0.05,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for AutoformerModel")
        self.horizon   = horizon
        self.label_len = label_len
        self.d_model   = d_model
        self.d_ff      = d_ff
        self.e_layers  = e_layers
        self.d_layers  = d_layers
        self.n_heads   = n_heads
        self.moving_avg = moving_avg
        self.factor    = factor
        self.dropout   = dropout
        self.epochs    = epochs
        self.lr        = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "AutoformerModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        net = _AutoformerNet(
            seq_len=ctx, label_len=self.label_len, pred_len=self.horizon, C=C,
            d_model=self.d_model, n_heads=self.n_heads,
            e_layers=self.e_layers, d_layers=self.d_layers,
            d_ff=self.d_ff, moving_avg=self.moving_avg,
            factor=self.factor, dropout=self.dropout,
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
