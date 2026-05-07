"""SegRNN adapter for TSDiag.

Faithful to the TSLib reference implementation (Lin et al. 2023, SegRNN):
  - Segment-and-encode: split seq_len into non-overlapping segments of seg_len,
    embed each segment with Linear(seg_len, d_model) + ReLU, then run GRU
  - Parallel decode: use positional + channel embeddings concatenated with
    the final GRU hidden state to predict all future segments simultaneously
  - Last-value normalization (seq_last subtraction, NOT RevIN)
    — this is TSLib's design; preserves shape while removing level shift

SynTSBench Table 18 hyperparams:
  seg_len=2, d_model=512, lr=0.0001, epochs=30.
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
# SegRNN network
# ---------------------------------------------------------------------------

class _SegRNNNet(nn.Module if _TORCH_AVAILABLE else object):
    """SegRNN: segment encoding + parallel decoding via GRU."""

    def __init__(self, seq_len: int, pred_len: int, C: int,
                 seg_len: int = 2, d_model: int = 512, dropout: float = 0.5):
        super().__init__()
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.C        = C
        self.seg_len  = seg_len
        self.d_model  = d_model

        # Number of segments
        self.seg_num_x = seq_len  // seg_len
        self.seg_num_y = pred_len // seg_len   # assumes pred_len % seg_len == 0

        # Segment embedding: seg_len → d_model
        self.value_embedding = nn.Sequential(
            nn.Linear(seg_len, d_model),
            nn.ReLU(),
        )

        # GRU encoder
        self.rnn = nn.GRU(
            input_size=d_model, hidden_size=d_model,
            num_layers=1, bias=True, batch_first=True, bidirectional=False,
        )

        # Positional and channel embeddings for parallel decode
        self.pos_emb     = nn.Parameter(torch.randn(self.seg_num_y, d_model // 2))
        self.channel_emb = nn.Parameter(torch.randn(C, d_model // 2))

        # Prediction head: d_model → seg_len
        self.predict = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, seg_len),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """x: (B, seq_len, C) → (B, pred_len, C)"""
        B, T, C = x.shape

        # Last-value normalization  (TSLib style — subtract last observed value)
        seq_last = x[:, -1:, :].detach()    # (B, 1, C)
        x = (x - seq_last).permute(0, 2, 1)  # (B, C, T)

        # Segment and embed: (B, C, T) → (B*C, seg_num_x, seg_len) → (B*C, seg_num_x, d_model)
        x = self.value_embedding(x.reshape(-1, self.seg_num_x, self.seg_len))

        # GRU encode: (B*C, seg_num_x, d_model) → hidden (1, B*C, d_model)
        _, hn = self.rnn(x)

        # Build decoder queries exactly as TSLib:
        # pos_emb: (seg_num_y, d/2) → (1, seg_num_y, d/2) → repeat(C,1,1) → (C, seg_num_y, d/2)
        # channel: (C, d/2)         → (C, 1, d/2)         → repeat(1, seg_num_y, 1) → (C, seg_num_y, d/2)
        # cat → (C, seg_num_y, d_model) → view(-1, 1, d_model) = (C*seg_num_y, 1, d_model)
        # → repeat(B, 1, 1) = (B*C*seg_num_y, 1, d_model)
        pos_emb = torch.cat([
            self.pos_emb.unsqueeze(0).repeat(C, 1, 1),                        # (C, seg_num_y, d/2)
            self.channel_emb.unsqueeze(1).repeat(1, self.seg_num_y, 1),        # (C, seg_num_y, d/2)
        ], dim=-1).view(-1, 1, self.d_model).repeat(B, 1, 1)                   # (B*C*seg_num_y, 1, d)

        # hn: (1, B*C, d_model) → repeat seg_num_y times along hidden dim
        # → (1, B*C, d_model * seg_num_y) → view(1, B*C*seg_num_y, d_model)
        hn_expanded = hn.repeat(1, 1, self.seg_num_y).view(1, -1, self.d_model)

        _, hy = self.rnn(pos_emb, hn_expanded)   # (1, B*C*seg_num_y, d_model)

        # Predict: (1, B*C*seg_num_y, d_model) → (1, B*C*seg_num_y, seg_len)
        y = self.predict(hy).view(-1, C, self.pred_len)  # (B, C, pred_len)

        # De-normalize and permute to (B, pred_len, C)
        y = y.permute(0, 2, 1) + seq_last
        return y


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class SegRNNModel(ForecastModel):
    """SegRNN adapter for TSDiag (TSLib-faithful).

    Parameters follow SynTSBench Table 18:
      seg_len=2, d_model=512, lr=0.0001, epochs=30.

    Requirements: pred_len must be divisible by seg_len (enforced at fit time).

    Parameters
    ----------
    horizon : int
    seg_len : int       Segment length (default 2, SynTSBench setting).
    d_model : int       GRU hidden dimension (default 512).
    dropout : float     Dropout before prediction head (default 0.5).
    epochs, lr, batch_size, device : training hyperparameters.
    """

    name = "SegRNN"

    def __init__(
        self,
        horizon: int,
        seg_len: int = 2,
        d_model: int = 512,
        dropout: float = 0.5,
        epochs: int = 30,
        lr: float = 1e-4,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required for SegRNNModel")
        self.horizon  = horizon
        self.seg_len  = seg_len
        self.d_model  = d_model
        self.dropout  = dropout
        self.epochs   = epochs
        self.lr       = lr
        self.batch_size = batch_size
        self.device = (
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "SegRNNModel":
        torch.manual_seed(seed)
        N, ctx, C = X.shape

        # Ensure divisibility
        seg_len = self.seg_len
        if ctx % seg_len != 0:
            seg_len = 1  # fallback to seg_len=1 (each step is a segment)
        if self.horizon % seg_len != 0:
            seg_len = 1

        net = _SegRNNNet(
            seq_len=ctx, pred_len=self.horizon, C=C,
            seg_len=seg_len, d_model=self.d_model, dropout=self.dropout,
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
