"""
TimesNet: Temporal 2D-Variation Modeling (Wu et al., ICLR 2023)
Converts 1D time series to 2D by folding at discovered periods, applies 2D conv (Inception).
Adapted for multivariate regression.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import PyTorchRegressor


class InceptionBlock(nn.Module):
    """Simplified Inception for 2D feature extraction."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.norm = nn.BatchNorm2d(out_channels * 4)

    def forward(self, x):
        out = torch.cat([
            self.conv1(x), self.conv3(x), self.conv5(x), self.pool_conv(x)
        ], dim=1)
        return F.gelu(self.norm(out))


class TimesBlock(nn.Module):
    def __init__(self, seq_len, d_model, d_ff, top_k=3):
        super().__init__()
        self.seq_len = seq_len
        self.top_k = min(top_k, max(1, seq_len // 2))
        self.d_model = d_model

        self.inception = InceptionBlock(d_model, d_ff)
        self.proj = nn.Linear(d_ff * 4, d_model)

    def forward(self, x):
        # x: (B, L, d_model)
        B, L, D = x.shape
        residual = x

        # FFT to find top-k periods
        x_freq = torch.fft.rfft(x, dim=1)
        amplitude = x_freq.abs().mean(dim=-1)  # (B, L//2+1)
        # Exclude DC component
        amplitude[:, 0] = 0
        _, top_indices = torch.topk(amplitude, self.top_k, dim=1)

        # For each period, fold 1D → 2D and apply inception
        results = []
        for k in range(self.top_k):
            period = top_indices[:, k].float().mean().long().item()
            period = max(2, min(period, L))

            # Pad to make L divisible by period
            n_periods = (L + period - 1) // period
            pad_len = n_periods * period - L
            x_padded = F.pad(x, (0, 0, 0, pad_len))  # pad time dim

            # Reshape: (B, n_periods, period, D) → (B, D, n_periods, period)
            x_2d = x_padded.reshape(B, n_periods, period, D).permute(0, 3, 1, 2)

            # Inception 2D conv
            out_2d = self.inception(x_2d)  # (B, d_ff*4, n_periods, period)

            # Project back
            out_2d = out_2d.permute(0, 2, 3, 1)  # (B, n_periods, period, d_ff*4)
            out_2d = self.proj(out_2d)  # (B, n_periods, period, d_model)

            # Reshape back to 1D and trim
            out_1d = out_2d.reshape(B, -1, D)[:, :L, :]
            results.append(out_1d)

        # Adaptive aggregation (mean for simplicity)
        out = torch.stack(results, dim=0).mean(dim=0)
        return out + residual


class TimesNetModel(nn.Module):
    def __init__(self, seq_len, n_features, d_model=64, d_ff=32,
                 n_layers=2, top_k=3, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.layers = nn.ModuleList([
            TimesBlock(seq_len, d_model, d_ff, top_k)
            for _ in range(n_layers)
        ])
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, seq_len, n_features)
        h = self.input_proj(x)
        for layer in self.layers:
            h = self.drop(layer(h))
        h = self.norm(h)
        return self.head(h[:, -1, :])


class TimesNet(PyTorchRegressor):
    def __init__(self, d_model=64, d_ff=32, n_layers=2,
                 top_k=3, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.top_k = top_k
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return TimesNetModel(
            seq_len, n_features,
            d_model=self.d_model, d_ff=self.d_ff,
            n_layers=self.n_layers, top_k=self.top_k,
            dropout=self.dropout
        )
