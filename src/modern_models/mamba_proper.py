"""
Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)
Proper implementation with input-dependent B, C, Δ (selective scan).
Adapted for multivariate regression.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import PyTorchRegressor


class SelectiveSSMBlock(nn.Module):
    """Single Mamba-style selective SSM block."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        d_inner = d_model * expand

        # Input projection (split into two paths for gating)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # 1D convolution for local context
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True
        )

        # SSM parameters (input-dependent)
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1, bias=False)  # B, C, dt

        # Diagonal A: parameterized as log for stability
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.log_A = nn.Parameter(torch.log(A))

        # dt projection
        self.dt_proj = nn.Linear(1, d_inner, bias=True)
        # Initialize dt bias for reasonable timescales
        with torch.no_grad():
            self.dt_proj.bias.uniform_(math.log(0.001), math.log(0.1))

        # D skip connection
        self.D = nn.Parameter(torch.ones(d_inner))

        # Output projection
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, L, d_model)
        B, L, _ = x.shape
        residual = x

        # Project and split
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_inner, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # 1D conv (causal)
        x_conv = self.conv1d(x_inner.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Input-dependent SSM parameters
        x_ssm = self.x_proj(x_conv)  # (B, L, 2*d_state + 1)
        B_input = x_ssm[:, :, :self.d_state]  # (B, L, d_state)
        C_input = x_ssm[:, :, self.d_state:2 * self.d_state]  # (B, L, d_state)
        dt_raw = x_ssm[:, :, -1:]  # (B, L, 1)

        # Discretize: dt = softplus(dt_proj(dt_raw))
        dt = F.softplus(self.dt_proj(dt_raw))  # (B, L, d_inner)

        # A: diagonal, negative for stability
        A = -torch.exp(self.log_A)  # (d_state,)

        # Selective scan (sequential for correctness, can be parallelized later)
        d_inner = x_conv.size(-1)
        h = torch.zeros(B, d_inner, self.d_state, device=x.device)
        ys = []

        for t in range(L):
            # Discretized A_bar = exp(dt * A)
            dt_t = dt[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0).unsqueeze(0))  # (B, d_inner, d_state)

            # Discretized B_bar = dt * B_input
            B_t = B_input[:, t, :].unsqueeze(1)  # (B, 1, d_state)
            B_bar = dt_t * B_t  # (B, d_inner, d_state)

            # State update: h = A_bar * h + B_bar * x_t
            x_t = x_conv[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            h = A_bar * h + B_bar * x_t

            # Output: y_t = C_t @ h + D * x_t
            C_t = C_input[:, t, :].unsqueeze(1)  # (B, 1, d_state)
            y_t = (C_t * h).sum(-1) + self.D * x_conv[:, t, :]  # (B, d_inner)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, d_inner)

        # Gating
        y = y * F.silu(z)

        # Output projection
        out = self.out_proj(y)
        return self.norm(out + residual)


class MambaModel(nn.Module):
    def __init__(self, n_features, seq_len, d_model=64, d_state=16,
                 n_layers=2, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.layers = nn.ModuleList([
            SelectiveSSMBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, seq_len, n_features)
        h = self.input_proj(x)  # (B, L, d_model)
        for layer in self.layers:
            h = self.drop(layer(h))
        h = self.norm(h)
        # Use last timestep
        return self.head(h[:, -1, :])


class MambaRegressor(PyTorchRegressor):
    def __init__(self, d_model=64, d_state=16, n_layers=2,
                 d_conv=4, expand=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_state = d_state
        self.n_layers = n_layers
        self.d_conv = d_conv
        self.expand = expand
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return MambaModel(
            n_features, seq_len,
            d_model=self.d_model, d_state=self.d_state,
            n_layers=self.n_layers, d_conv=self.d_conv,
            expand=self.expand, dropout=self.dropout
        )
