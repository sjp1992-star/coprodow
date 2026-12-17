"""
Recurrent base models: LSTM, bidirectional LSTM, and GRU.

Added 2026-07-09 so the benchmark covers the recurrent architectures that
dominate the Dow soft-sensor literature (slow-feature LSTM, derivative-memory
LSTM, self-attention BiLSTM, etc.). These are standard recurrent regressors,
not reimplementations of any single published variant; the point is to test
whether recurrent models, like the other deep architectures, collapse into the
same deployed band once online bias correction is in place.

Interface: consume (batch, seq_len, n_features), return (batch, 1) via the
last-timestep hidden state, following the PyTorchRegressor convention.
"""

import torch
import torch.nn as nn
from .base import PyTorchRegressor


class _RNNModel(nn.Module):
    def __init__(self, n_features, hidden, num_layers, cell, bidirectional, dropout):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        out, _ = self.rnn(x)          # (batch, seq_len, hidden * n_dir)
        return self.head(out[:, -1])  # last-timestep representation -> scalar


class _RecurrentRegressor(PyTorchRegressor):
    """Shared recurrent wrapper; subclasses set cell / bidirectional."""

    CELL = "lstm"
    BIDIRECTIONAL = False

    def __init__(self, hidden=128, num_layers=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.hidden = hidden
        self.num_layers = num_layers
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return _RNNModel(n_features, self.hidden, self.num_layers,
                         self.CELL, self.BIDIRECTIONAL, self.dropout)


class LSTM(_RecurrentRegressor):
    CELL = "lstm"
    BIDIRECTIONAL = False


class BiLSTM(_RecurrentRegressor):
    CELL = "lstm"
    BIDIRECTIONAL = True


class GRU(_RecurrentRegressor):
    CELL = "gru"
    BIDIRECTIONAL = False
