"""
TSMixer: Time-Series Mixer (Chen et al., 2023, Google)
MLP-Mixer for time series: alternates time-mixing and feature-mixing.
Adapted for multivariate regression.
"""

import torch
import torch.nn as nn
from .base import PyTorchRegressor


class MixerBlock(nn.Module):
    def __init__(self, seq_len, n_features, hidden_time=64, hidden_feat=64, dropout=0.1):
        super().__init__()
        # Time-mixing: MLP applied across time dimension
        self.norm1 = nn.LayerNorm(n_features)
        self.time_mix = nn.Sequential(
            nn.Linear(seq_len, hidden_time),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_time, seq_len),
            nn.Dropout(dropout),
        )
        # Feature-mixing: MLP applied across feature dimension
        self.norm2 = nn.LayerNorm(n_features)
        self.feat_mix = nn.Sequential(
            nn.Linear(n_features, hidden_feat),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feat, n_features),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        # Time-mixing (transpose, apply MLP, transpose back)
        residual = x
        h = self.norm1(x)
        h = h.permute(0, 2, 1)  # (batch, n_features, seq_len)
        h = self.time_mix(h)
        h = h.permute(0, 2, 1)  # (batch, seq_len, n_features)
        x = residual + h

        # Feature-mixing
        residual = x
        h = self.norm2(x)
        h = self.feat_mix(h)
        x = residual + h
        return x


class TSMixerModel(nn.Module):
    def __init__(self, seq_len, n_features, n_blocks=3,
                 hidden_time=64, hidden_feat=64, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            MixerBlock(seq_len, n_features, hidden_time, hidden_feat, dropout)
            for _ in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(n_features)
        self.head = nn.Linear(seq_len * n_features, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x.reshape(x.size(0), -1)
        return self.head(x)


class TSMixer(PyTorchRegressor):
    def __init__(self, n_blocks=3, hidden_time=64, hidden_feat=64,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.n_blocks = n_blocks
        self.hidden_time = hidden_time
        self.hidden_feat = hidden_feat
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return TSMixerModel(
            seq_len, n_features,
            n_blocks=self.n_blocks,
            hidden_time=self.hidden_time,
            hidden_feat=self.hidden_feat,
            dropout=self.dropout
        )
