"""Vanilla Transformer regressor (encoder over time, last-step head).

Faithful re-implementation of the plain Transformer used in the FCC benchmark
(Cao 2026, cep-fcc-benchmark/code.py :: TransformerRegressor): project each
timestep's features to d_model, add sinusoidal positional encoding, run a
TransformerEncoder over the time axis, and regress from the LAST timestep.
Parameterised with d_ff / dropout so the tuned configuration from our
fair_benchmark can be reproduced.

Re-implemented here (NOT imported from cep-fcc-benchmark/code.py) because that
file imports scikit-learn at module load, and importing sklearn before PyTorch
training corrupts torch memory on macOS (see modern_models/base.py).
"""
import math

import torch
import torch.nn as nn

from .base import PyTorchRegressor


class _PosEnc(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class VanillaTransformerModel(nn.Module):
    def __init__(self, seq_len, n_features, d_model=64, nhead=4, num_layers=2,
                 d_ff=128, dropout=0.1):
        super().__init__()
        self.input_fc = nn.Linear(n_features, d_model)
        self.pos = _PosEnc(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.output_fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        x = self.input_fc(x)
        x = self.pos(x)
        x = self.encoder(x)
        return self.output_fc(x[:, -1, :])


class VanillaTransformer(PyTorchRegressor):
    name = "Transformer"

    def __init__(self, d_model=64, nhead=4, num_layers=2, d_ff=128, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return VanillaTransformerModel(
            seq_len, n_features, d_model=self.d_model, nhead=self.nhead,
            num_layers=self.num_layers, d_ff=self.d_ff, dropout=self.dropout,
        )
