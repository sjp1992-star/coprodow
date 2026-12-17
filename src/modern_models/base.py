"""
Unified sklearn-compatible interface for all PyTorch time-series models.
Handles: data conversion, training loop, early stopping, seed management.
"""

import os
# PyTorch 2.8.0 on macOS ARM: dynamo/compile causes training loop deadlocks
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# IMPORTANT: Do NOT import sklearn at module level or before torch training.
# On macOS ARM + PyTorch 2.8.0, sklearn import corrupts torch memory.


class SimpleScaler:
    """Minimal StandardScaler replacement that avoids sklearn import."""
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        return (X * self.std_ + self.mean_).astype(np.float32)


class PyTorchRegressor:
    """Sklearn-compatible wrapper for PyTorch sequence models.

    Subclasses must implement `_build_model(input_dim, seq_len) -> nn.Module`.
    The model receives input of shape (batch, seq_len, n_features) and outputs (batch, 1).
    """

    def __init__(self, lr=1e-3, weight_decay=0, batch_size=256,
                 max_epochs=200, patience=20, seed=42, device=None,
                 scale_y=True):
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scale_y = scale_y  # Set False if y is already normalized

    def _build_model(self, n_features, seq_len):
        raise NotImplementedError

    def _reshape_input(self, X):
        """Reshape flat input to (batch, seq_len, n_features).
        Subclasses can override if they need a different shape.
        """
        if X.ndim == 2:
            # Flat input: try to infer seq_len from stored metadata
            if hasattr(self, 'seq_len_') and hasattr(self, 'n_features_'):
                return X.reshape(X.shape[0], self.seq_len_, self.n_features_)
            else:
                # No temporal structure: treat as seq_len=1
                return X.reshape(X.shape[0], 1, X.shape[1])
        return X  # Already 3D

    def fit(self, X, y, X_val=None, y_val=None, seq_len=None, n_features=None):
        """Train the model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_flat_features) or (n_samples, seq_len, n_features)
        y : array-like, shape (n_samples,)
        X_val, y_val : optional validation data for early stopping
        seq_len : int, optional. If X is flat, specify the sequence length for reshaping.
        n_features : int, optional. If X is flat, specify feature count.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Store reshape metadata
        if seq_len is not None and n_features is not None:
            self.seq_len_ = seq_len
            self.n_features_ = n_features
        elif X.ndim == 3:
            self.seq_len_ = X.shape[1]
            self.n_features_ = X.shape[2]
        else:
            self.seq_len_ = 1
            self.n_features_ = X.shape[1]

        # Normalize y (skip if data is already pre-scaled, e.g. FCC from load_fcc_data)
        if self.scale_y:
            self.y_scaler_ = SimpleScaler()
            y_scaled = self.y_scaler_.fit_transform(np.asarray(y).reshape(-1, 1)).ravel()
        else:
            self.y_scaler_ = None
            y_scaled = np.asarray(y, dtype=np.float32)

        # Normalize X (fit on training data only, applied per-feature on flat input)
        X_flat = np.asarray(X, dtype=np.float32)
        if X_flat.ndim == 3:
            orig_shape = X_flat.shape
            X_2d = X_flat.reshape(X_flat.shape[0], -1)
            self.x_scaler_ = SimpleScaler()
            X_2d = self.x_scaler_.fit_transform(X_2d)
            X_flat = X_2d.reshape(orig_shape)
        else:
            self.x_scaler_ = SimpleScaler()
            X_flat = self.x_scaler_.fit_transform(X_flat)

        # Reshape and convert
        X_3d = self._reshape_input(X_flat.astype(np.float32))
        X_t = torch.tensor(X_3d, dtype=torch.float32)
        y_t = torch.tensor(y_scaled, dtype=torch.float32).unsqueeze(1)

        # Build model
        self.model_ = self._build_model(self.n_features_, self.seq_len_).to(self.device)
        optimizer = torch.optim.AdamW(self.model_.parameters(),
                                       lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs)
        criterion = nn.MSELoss()

        # Validation data
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val_flat = np.asarray(X_val, dtype=np.float32)
            if X_val_flat.ndim == 3:
                vs = X_val_flat.shape
                X_val_flat = self.x_scaler_.transform(X_val_flat.reshape(vs[0], -1)).reshape(vs)
            else:
                X_val_flat = self.x_scaler_.transform(X_val_flat)
            X_val_3d = self._reshape_input(X_val_flat.astype(np.float32))
            X_val_t = torch.tensor(X_val_3d, dtype=torch.float32).to(self.device)
            if self.y_scaler_ is not None:
                y_val_scaled = self.y_scaler_.transform(
                    np.asarray(y_val).reshape(-1, 1)).ravel()
            else:
                y_val_scaled = np.asarray(y_val, dtype=np.float32)
            y_val_t = torch.tensor(y_val_scaled, dtype=torch.float32).unsqueeze(1).to(self.device)

        # Training loop
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        for epoch in range(self.max_epochs):
            self.model_.train()
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            # Early stopping on validation
            if has_val:
                self.model_.eval()
                with torch.no_grad():
                    val_pred = self.model_(X_val_t)
                    val_loss = criterion(val_pred, y_val_t).item()
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in self.model_.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict(self, X):
        self.model_.eval()
        X_flat = np.asarray(X, dtype=np.float32)
        if X_flat.ndim == 3:
            xs = X_flat.shape
            X_flat = self.x_scaler_.transform(X_flat.reshape(xs[0], -1)).reshape(xs)
        else:
            X_flat = self.x_scaler_.transform(X_flat)
        X_3d = self._reshape_input(X_flat.astype(np.float32))
        X_t = torch.tensor(X_3d, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            # Predict in batches to avoid OOM
            preds = []
            for i in range(0, len(X_t), self.batch_size):
                batch = X_t[i:i + self.batch_size]
                preds.append(self.model_(batch).cpu().numpy())
            y_scaled = np.concatenate(preds, axis=0)
        if self.y_scaler_ is not None:
            y_orig = self.y_scaler_.inverse_transform(y_scaled).ravel()
        else:
            y_orig = y_scaled.ravel()
        return y_orig

    def get_n_params(self):
        if hasattr(self, 'model_'):
            return sum(p.numel() for p in self.model_.parameters())
        return 0
