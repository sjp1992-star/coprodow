"""
DLinear: Are Transformers Effective for Time Series Forecasting? (Zeng et al., AAAI 2023)
Decomposes time series into trend + seasonal, applies separate linear layers.
Adapted for regression (predict single target from multivariate input sequence).
"""

import torch
import torch.nn as nn
from .base import PyTorchRegressor


class MovingAvgBlock(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        # x: (batch, seq_len, features)
        # AvgPool1d expects (batch, channels, length)
        out = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return out


class DLinearModel(nn.Module):
    def __init__(self, seq_len, n_features, kernel_size=3):
        super().__init__()
        self.decomp = MovingAvgBlock(kernel_size)
        flat_dim = seq_len * n_features
        self.trend_linear = nn.Linear(flat_dim, 1)
        self.seasonal_linear = nn.Linear(flat_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        trend = self.decomp(x)
        seasonal = x - trend
        trend_flat = trend.reshape(x.size(0), -1)
        seasonal_flat = seasonal.reshape(x.size(0), -1)
        return self.trend_linear(trend_flat) + self.seasonal_linear(seasonal_flat)


class DLinear(PyTorchRegressor):
    def __init__(self, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def _build_model(self, n_features, seq_len):
        return DLinearModel(seq_len, n_features, self.kernel_size)
