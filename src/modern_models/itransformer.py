"""
iTransformer: Inverted Transformers Are Effective for Time Series Forecasting (Liu et al., ICLR 2024)
Treats each variable as a token (inverted attention over feature dimension).
Adapted for multivariate regression.
"""

import torch
import torch.nn as nn
from .base import PyTorchRegressor


class iTransformerModel(nn.Module):
    def __init__(self, seq_len, n_features, d_model=64, nhead=4,
                 num_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.n_features = n_features

        # Each variable's time series is embedded independently
        # Input: (batch, seq_len) per variable -> (batch, d_model)
        self.var_embed = nn.Linear(seq_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        # Transformer operates over variable dimension
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Aggregate all variable tokens for regression
        self.head = nn.Sequential(
            nn.Linear(n_features * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        B, L, C = x.shape

        # Invert: each variable becomes a token, time becomes feature
        # (batch, n_features, seq_len)
        x_inv = x.permute(0, 2, 1)

        # Embed each variable's time series
        tokens = self.var_embed(x_inv)  # (batch, n_features, d_model)
        tokens = tokens + self.pos_embed
        tokens = self.dropout(tokens)

        # Transformer across variables
        out = self.encoder(tokens)
        out = self.norm(out)  # (batch, n_features, d_model)

        # Flatten and predict
        out_flat = out.reshape(B, -1)  # (batch, n_features * d_model)
        return self.head(out_flat)


class iTransformer(PyTorchRegressor):
    def __init__(self, d_model=64, nhead=4, num_layers=2,
                 d_ff=128, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return iTransformerModel(
            seq_len, n_features,
            d_model=self.d_model, nhead=self.nhead,
            num_layers=self.num_layers, d_ff=self.d_ff,
            dropout=self.dropout
        )
