"""
PatchTST: A Time Series is Worth 64 Words (Nie et al., ICLR 2023)
Segments time series into patches, treats them as tokens for Transformer.
Adapted for multivariate regression (predict single target).
"""

import math
import torch
import torch.nn as nn
from .base import PyTorchRegressor


class PatchTSTModel(nn.Module):
    def __init__(self, seq_len, n_features, patch_len=4, stride=2,
                 d_model=64, nhead=4, num_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_features = n_features

        # Number of patches per channel
        self.n_patches = max(1, (seq_len - patch_len) // stride + 1)

        # Per-channel patch embedding: flatten patch → project to d_model
        self.patch_embed = nn.Linear(patch_len * n_features, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Positional encoding (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        B, L, C = x.shape

        # Create patches: (batch, n_patches, patch_len * n_features)
        patches = []
        for i in range(self.n_patches):
            start = i * self.stride
            end = start + self.patch_len
            if end > L:
                # Pad last patch
                patch = torch.zeros(B, self.patch_len, C, device=x.device)
                patch[:, :L - start, :] = x[:, start:, :]
            else:
                patch = x[:, start:end, :]
            patches.append(patch.reshape(B, -1))
        patches = torch.stack(patches, dim=1)  # (B, n_patches, patch_len*C)

        # Embed patches
        tokens = self.patch_embed(patches)  # (B, n_patches, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, n_patches+1, d_model)
        tokens = tokens + self.pos_embed[:, :tokens.size(1), :]
        tokens = self.dropout(tokens)

        # Transformer
        out = self.encoder(tokens)
        out = self.norm(out)

        # Use CLS token for regression
        return self.head(out[:, 0, :])


class PatchTST(PyTorchRegressor):
    def __init__(self, patch_len=4, stride=2, d_model=64, nhead=4,
                 num_layers=2, d_ff=128, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.dropout = dropout

    def _build_model(self, n_features, seq_len):
        return PatchTSTModel(
            seq_len, n_features,
            patch_len=self.patch_len, stride=self.stride,
            d_model=self.d_model, nhead=self.nhead,
            num_layers=self.num_layers, d_ff=self.d_ff,
            dropout=self.dropout
        )
