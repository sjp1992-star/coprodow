#!/usr/bin/env python3
"""
KSF-Net: Knowledge-guided Slow Feature Network
================================================
A modular soft-sensing pipeline for industrial time-series with:
  Module 1: Knowledge-Guided Variable Selection (KIV + Stability Lasso)
  Module 2: Slow Feature Analysis (SFA) decomposition
  Module 3: Dual-branch regression (slow Ridge + fast HistGBDT/LSTM)

Validated on:
  - Dow Chemical Data Challenge (impurity prediction, distillation column drift)
  - FCC Co-processing Benchmark (renewable carbon tracking)

Authors: Jianping Su, Liang Cao
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import copy
import json
import os
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
    SGDRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Optional imports
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

if os.environ.get("KSF_DISABLE_TORCH_IMPORT", "0") == "1":
    HAS_TORCH = False
else:
    try:
        import torch
        import torch.nn as nn
        HAS_TORCH = True
    except Exception:
        HAS_TORCH = False

# ARRC was extracted to its own module on the publish-cep-2026 branch
# (2026-05-02). Re-exported here so existing callers that do
# `from ksf_net import RecursiveResidualCorrector` keep working.
from arrc import RecursiveResidualCorrector  # noqa: F401, E402


# =============================================================================
# Configuration and data loaders (re-exported from data_loaders)
# =============================================================================
# These constants and functions live in `data_loaders.py` since 2026-05-02
# (publish-cep-2026 branch). Re-exported here so the 30+ runner scripts that do
# `from ksf_net import load_dow_data, DOW_KIVS, ...` keep working unchanged.
from data_loaders import (  # noqa: F401, E402
    BUNDLE_ROOT,
    DOW_DIR,
    FCC_CSV_CANDIDATES,
    RESULTS_DIR,
    SEED,
    SAFE_N_JOBS,
    DOW_PRIMARY_FLOWS,
    DOW_PRIMARY_LEVELS,
    DOW_PRIMARY_PRESSURES,
    DOW_PRIMARY_DPS,
    DOW_PRIMARY_TEMPS,
    DOW_SECONDARY_COMP,
    DOW_SECONDARY_FLOWS,
    DOW_SECONDARY_PRESSURES,
    DOW_SECONDARY_TEMPS,
    DOW_FEED_COL,
    DOW_DERIVED,
    DOW_KIVS,
    FCC_KIVS,
    load_dow_data,
    prepare_dow_features,
    load_fcc_data,
    resolve_kiv_indices,
    _filter_windowed_kiv_indices,
)



# =============================================================================
# Module 1: Knowledge-Guided Variable Selection
# =============================================================================
class KnowledgeGuidedSelector(BaseEstimator, TransformerMixin):
    """Knowledge-Guided Variable Selection with stability weighting.
    
    Three-step approach:
      Step 1: Always include KIV (Knowledge-Informed Variables)
      Step 2: Bootstrap ElasticNet on non-KIV residuals to estimate stability
      Step 3: Union of KIV + top-k non-KIV by stability-weighted importance
    
    Parameters
    ----------
    kiv_indices : list of int
        Indices of knowledge-informed variables (always kept).
    max_extra_features : int
        Maximum number of non-KIV features to add from data-driven selection.
    alpha : float
        Regularization strength for ElasticNet ranking.
    stability_threshold : float
        Minimum bootstrap selection frequency for preferred candidates.
    n_bootstrap : int
        Number of bootstrap rounds for stability estimation.
    bootstrap_frac : float
        Fraction of samples per bootstrap round.
    random_state : int
        Random seed for reproducible bootstrap sampling.
    """
    
    def __init__(
        self,
        kiv_indices: List[int] = None,
        max_extra_features: int = 15,
        alpha: float = 0.01,
        stability_threshold: float = 0.5,
        n_bootstrap: int = 30,
        bootstrap_frac: float = 0.7,
        selection_mode: Literal["hard_union", "soft_prior"] = "hard_union",
        max_extra_ratio: float = 0.15,
        min_kiv_keep: int = 0,
        kiv_soft_quantile: float = 0.85,
        random_state: int = SEED,
    ):
        self.kiv_indices = kiv_indices or []
        self.max_extra_features = max_extra_features
        self.alpha = alpha
        self.stability_threshold = stability_threshold
        self.n_bootstrap = n_bootstrap
        self.bootstrap_frac = bootstrap_frac
        self.selection_mode = selection_mode
        self.max_extra_ratio = max_extra_ratio
        self.min_kiv_keep = min_kiv_keep
        self.kiv_soft_quantile = kiv_soft_quantile
        self.random_state = random_state
        self.selected_indices_ = None
        self.importance_scores_ = None
        self.stability_scores_ = None
        self.raw_scores_ = None
        self.effective_extra_ = 0
        self.target_k_ = 0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "KnowledgeGuidedSelector":
        n_samples, n_features = X.shape
        kiv_valid = sorted(set(i for i in self.kiv_indices if 0 <= int(i) < n_features))
        non_kiv = [i for i in range(n_features) if i not in kiv_valid]
        self.importance_scores_ = np.zeros(n_features, dtype=float)
        self.stability_scores_ = np.zeros(n_features, dtype=float)
        self.raw_scores_ = np.zeros(n_features, dtype=float)

        if len(non_kiv) == 0:
            self.selected_indices_ = kiv_valid
            self.importance_scores_[kiv_valid] = 1.0
            self.stability_scores_[kiv_valid] = 1.0
            self.raw_scores_[kiv_valid] = 1.0
            self.effective_extra_ = 0
            self.target_k_ = len(self.selected_indices_)
            return self

        # Step 1: Fit Ridge on KIV features to get residual
        if len(kiv_valid) > 0:
            X_kiv = X[:, kiv_valid]
            ridge_kiv = Ridge(alpha=1.0)
            ridge_kiv.fit(X_kiv, y)
            residual = y - ridge_kiv.predict(X_kiv)
        else:
            residual = y.copy()

        # Step 2: Rank non-KIV features by ElasticNet coefficients on residual
        X_non_kiv = X[:, non_kiv]

        # Standardize for fair coefficient comparison
        sc = StandardScaler()
        X_nk_scaled = sc.fit_transform(X_non_kiv)

        # Step 2b: Bootstrap stability on ElasticNet selections
        n_boot = max(1, int(self.n_bootstrap))
        bs_frac = float(np.clip(self.bootstrap_frac, 0.1, 1.0))
        bs_size = max(10, int(n_samples * bs_frac))

        rng = np.random.default_rng(self.random_state)
        select_counts = np.zeros(len(non_kiv), dtype=np.float64)
        coef_sum = np.zeros(len(non_kiv), dtype=np.float64)

        for b in range(n_boot):
            if n_boot == 1:
                idx = np.arange(n_samples)
            else:
                idx = rng.choice(n_samples, size=bs_size, replace=True)

            enet = ElasticNet(
                alpha=self.alpha,
                l1_ratio=0.5,
                max_iter=2000,
                tol=1e-3,
                random_state=None if self.random_state is None else self.random_state + b,
            )
            enet.fit(X_nk_scaled[idx], residual[idx])

            coef_abs = np.abs(enet.coef_)
            select_counts += (coef_abs > 1e-8).astype(float)
            coef_sum += coef_abs

        stability = select_counts / n_boot
        coef_mean = coef_sum / n_boot
        # Stability-weighted importance favors variables that are both strong and repeatable.
        score = stability * coef_mean
        for i, idx in enumerate(non_kiv):
            self.importance_scores_[idx] = score[i]
            self.stability_scores_[idx] = stability[i]
            self.raw_scores_[idx] = score[i]

        if self.selection_mode == "hard_union":
            non_kiv_max = float(score.max()) if len(score) > 0 else 0.0
            for idx in kiv_valid:
                # Keep legacy hard-union behavior: KIV always outrank non-KIV.
                self.importance_scores_[idx] = non_kiv_max + 1.0
                self.stability_scores_[idx] = 1.0
                self.raw_scores_[idx] = self.importance_scores_[idx]

            ranked_idx = sorted(
                range(len(non_kiv)),
                key=lambda i: (stability[i], score[i], coef_mean[i]),
                reverse=True,
            )
            preferred = [
                non_kiv[i]
                for i in ranked_idx
                if stability[i] >= self.stability_threshold and coef_mean[i] > 1e-10
            ]
            fallback = [
                non_kiv[i]
                for i in ranked_idx
                if coef_mean[i] > 1e-10 and non_kiv[i] not in preferred
            ]
            extra = (preferred + fallback)[: self.max_extra_features]
            self.selected_indices_ = sorted(set(kiv_valid) | set(extra))
            self.effective_extra_ = len(extra)
            self.target_k_ = len(self.selected_indices_)
            return self

        if self.selection_mode != "soft_prior":
            raise ValueError(f"Unsupported selection_mode: {self.selection_mode}")

        # Soft-prior mode: KIV receive quantile-level prior score instead of hard top rank.
        q = float(np.clip(self.kiv_soft_quantile, 0.0, 1.0))
        kiv_score = float(np.quantile(score, q)) if len(score) > 0 else 0.0
        for idx in kiv_valid:
            self.importance_scores_[idx] = kiv_score
            self.stability_scores_[idx] = 1.0
            self.raw_scores_[idx] = kiv_score

        n_non_kiv = len(non_kiv)
        effective_extra = min(
            int(self.max_extra_features),
            max(5, int(float(self.max_extra_ratio) * n_non_kiv)) if n_non_kiv > 0 else 0,
        )
        target_k = min(n_features, len(kiv_valid) + max(0, effective_extra))

        ranked_all = sorted(
            range(n_features),
            key=lambda i: (self.importance_scores_[i], self.stability_scores_[i], -i),
            reverse=True,
        )
        selected = ranked_all[:target_k]

        min_kiv = max(0, int(self.min_kiv_keep))
        if min_kiv > 0 and len(kiv_valid) > 0:
            selected_set = set(selected)
            selected_kiv = [idx for idx in selected if idx in kiv_valid]
            needed = min(min_kiv, len(kiv_valid)) - len(selected_kiv)
            if needed > 0:
                missing_kiv = [idx for idx in kiv_valid if idx not in selected_set]
                missing_kiv = sorted(
                    missing_kiv,
                    key=lambda i: (self.importance_scores_[i], self.stability_scores_[i]),
                    reverse=True,
                )
                for idx in missing_kiv[:needed]:
                    selected.append(idx)
                selected = sorted(
                    set(selected),
                    key=lambda i: (self.importance_scores_[i], self.stability_scores_[i], -i),
                    reverse=True,
                )
                # Trim lowest-scoring non-KIV first to keep target size.
                while len(selected) > target_k:
                    drop_pos = None
                    for pos in range(len(selected) - 1, -1, -1):
                        if selected[pos] not in kiv_valid:
                            drop_pos = pos
                            break
                    if drop_pos is None:
                        drop_pos = len(selected) - 1
                    selected.pop(drop_pos)

        self.selected_indices_ = sorted(set(selected))
        self.effective_extra_ = max(0, effective_extra)
        self.target_k_ = int(target_k)
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.selected_indices_]
    
    def get_selection_summary(self, feature_names: List[str] = None) -> pd.DataFrame:
        """Return a DataFrame summarizing selection results."""
        n = len(self.importance_scores_)
        names = feature_names if feature_names else [f"f{i}" for i in range(n)]
        df = pd.DataFrame({
            "feature": names[:n],
            "importance": self.importance_scores_[:n],
            "raw_score": self.raw_scores_[:n] if self.raw_scores_ is not None else np.nan,
            "stability_score": self.stability_scores_[:n] if self.stability_scores_ is not None else np.nan,
            "is_kiv": [i in self.kiv_indices for i in range(n)],
            "selected": [i in self.selected_indices_ for i in range(n)],
            "selection_mode": [self.selection_mode] * n,
            "effective_extra": [self.effective_extra_] * n,
            "target_k": [self.target_k_] * n,
        })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)


# =============================================================================
# Module 2: Slow Feature Analysis (SFA)
# =============================================================================
class SlowFeatureAnalysis(BaseEstimator, TransformerMixin):
    """Slow Feature Analysis for temporal decomposition.
    
    Extracts slowly-varying components from time-series data.
    The slowest features capture drift/aging trends;
    the fastest features capture rapid process dynamics.
    
    Parameters
    ----------
    n_slow : int
        Number of slow features to extract.
    n_fast : int
        Number of fast features to extract.
    whiten : bool
        Whether to whiten the data before SFA.
    """
    
    def __init__(self, n_slow: int = 5, n_fast: int = 5, whiten: bool = True):
        self.n_slow = n_slow
        self.n_fast = n_fast
        self.whiten = whiten
        self.W_slow_ = None
        self.W_fast_ = None
        self.scaler_ = None
        self.whitening_matrix_ = None
    
    def fit(self, X: np.ndarray, y=None) -> "SlowFeatureAnalysis":
        """Fit SFA on training data.
        
        Computes the projection matrices for slow and fast features
        by solving the generalized eigenvalue problem on the
        temporal derivative covariance matrix.
        """
        n_samples, n_features = X.shape
        n_components = self.n_slow + self.n_fast
        
        if n_components > n_features:
            n_components = n_features
            self.n_slow = min(self.n_slow, n_features // 2)
            self.n_fast = n_components - self.n_slow
        
        # Center the data
        self.scaler_ = StandardScaler(with_std=self.whiten)
        X_centered = self.scaler_.fit_transform(X)
        
        if self.whiten:
            # PCA whitening for numerical stability
            cov = np.cov(X_centered, rowvar=False)
            eigvals, eigvecs = eigh(cov)
            # Keep components with positive eigenvalues
            pos = eigvals > 1e-10
            eigvals = eigvals[pos]
            eigvecs = eigvecs[:, pos]
            # Whitening transform
            self.whitening_matrix_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals))
            X_white = X_centered @ self.whitening_matrix_
        else:
            X_white = X_centered
            self.whitening_matrix_ = np.eye(n_features)
        
        d_white = X_white.shape[1]
        n_components = min(n_components, d_white)
        
        # Temporal derivative
        dX = np.diff(X_white, axis=0)
        
        # Covariance of temporal derivative
        cov_dX = np.cov(dX, rowvar=False)
        if cov_dX.ndim == 0:
            cov_dX = np.array([[cov_dX]])
        
        # Eigendecomposition: smallest eigenvalues = slowest features
        eigvals, eigvecs = eigh(cov_dX)
        
        # Slow features: smallest eigenvalues (least temporal variation)
        self.W_slow_ = eigvecs[:, :self.n_slow]
        # Fast features: largest eigenvalues (most temporal variation)
        self.W_fast_ = eigvecs[:, -self.n_fast:] if self.n_fast > 0 else np.empty((d_white, 0))
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data into slow + fast features."""
        X_centered = self.scaler_.transform(X)
        X_white = X_centered @ self.whitening_matrix_
        
        S_slow = X_white @ self.W_slow_
        S_fast = X_white @ self.W_fast_ if self.n_fast > 0 else np.empty((len(X), 0))
        
        return np.hstack([S_slow, S_fast])
    
    def transform_slow(self, X: np.ndarray) -> np.ndarray:
        """Extract only slow features."""
        X_centered = self.scaler_.transform(X)
        X_white = X_centered @ self.whitening_matrix_
        return X_white @ self.W_slow_
    
    def transform_fast(self, X: np.ndarray) -> np.ndarray:
        """Extract only fast features."""
        X_centered = self.scaler_.transform(X)
        X_white = X_centered @ self.whitening_matrix_
        return X_white @ self.W_fast_


# =============================================================================
# Module 3: Dual-Branch Regression
# =============================================================================
class DualBranchRegressor(BaseEstimator):
    """Dual-branch regression combining slow and fast feature predictions.
    
    Branch A (slow): Ridge regression on slow features → captures trends/drift
    Branch B (fast): HistGBDT on fast features → captures dynamics
    Fusion: ŷ = α * ŷ_slow + (1-α) * ŷ_fast, α optimized on validation set
    
    Parameters
    ----------
    slow_model : estimator
        Model for slow branch (default: Ridge).
    fast_model : estimator
        Model for fast branch (default: HistGBDT).
    alpha : float or 'auto'
        Fusion weight. If 'auto', optimized on validation data.
    """
    
    def __init__(
        self,
        slow_model=None,
        fast_model=None,
        alpha="auto",
        fusion_mode: str = "alpha",
        fusion_oof_splits: int = 3,
    ):
        self.slow_model = slow_model or Ridge(alpha=1.0)
        self.fast_model = fast_model or HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=300, random_state=SEED
        )
        self.alpha = alpha
        self.fusion_mode = fusion_mode
        self.fusion_oof_splits = fusion_oof_splits
        self.alpha_ = 0.5  # fitted value
        self.meta_fusion_model_ = None
        self.meta_scaler_ = None
        self.effective_fusion_mode_ = fusion_mode
        self.fusion_warning_ = None

    def _meta_features(self, pred_slow: np.ndarray, pred_fast: np.ndarray) -> np.ndarray:
        pred_slow = np.asarray(pred_slow, dtype=float).ravel()
        pred_fast = np.asarray(pred_fast, dtype=float).ravel()
        return np.column_stack(
            [
                pred_slow,
                pred_fast,
                pred_slow - pred_fast,
                pred_slow * pred_fast,
            ]
        )

    def _fit_alpha_from_predictions(self, pred_slow: np.ndarray, pred_fast: np.ndarray, y_true: np.ndarray) -> float:
        pred_slow = np.asarray(pred_slow, dtype=float).ravel()
        pred_fast = np.asarray(pred_fast, dtype=float).ravel()
        y_true = np.asarray(y_true, dtype=float).ravel()
        diff = pred_slow - pred_fast
        denom = float(np.dot(diff, diff))
        if denom < 1e-12:
            return 0.5
        alpha = float(np.dot(y_true - pred_fast, diff) / denom)
        return float(np.clip(alpha, 0.0, 1.0))

    def _alpha_predict(self, pred_slow: np.ndarray, pred_fast: np.ndarray) -> np.ndarray:
        return self.alpha_ * pred_slow + (1.0 - self.alpha_) * pred_fast

    def _collect_oof_predictions(self, X_slow, X_fast, y) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples = int(len(y))
        n_splits = max(2, int(self.fusion_oof_splits))
        if n_samples <= n_splits:
            raise ValueError(f"n_samples={n_samples} too small for n_splits={n_splits}")

        pred_slow = np.zeros(n_samples, dtype=float)
        pred_fast = np.zeros(n_samples, dtype=float)
        covered = np.zeros(n_samples, dtype=bool)

        tscv = TimeSeriesSplit(n_splits=n_splits)
        for tr_idx, te_idx in tscv.split(X_slow):
            if len(tr_idx) < 2 or len(te_idx) == 0:
                continue
            slow_fold = clone(self.slow_model)
            fast_fold = clone(self.fast_model)
            slow_fold.fit(X_slow[tr_idx], y[tr_idx])
            fast_fold.fit(X_fast[tr_idx], y[tr_idx])
            pred_slow[te_idx] = slow_fold.predict(X_slow[te_idx])
            pred_fast[te_idx] = fast_fold.predict(X_fast[te_idx])
            covered[te_idx] = True

        if covered.sum() < max(5, n_samples // 4):
            raise ValueError("insufficient OOF coverage")
        return pred_slow, pred_fast, covered
    
    def fit(self, X_slow, X_fast, y, X_slow_val=None, X_fast_val=None, y_val=None):
        """Fit both branches and optimize fusion weight."""
        self.meta_fusion_model_ = None
        self.meta_scaler_ = None
        self.fusion_warning_ = None
        self.effective_fusion_mode_ = self.fusion_mode

        if self.fusion_mode in {"alpha_oof", "meta_ridge", "meta_ridge_oof"}:
            try:
                pslow_oof, pfast_oof, covered = self._collect_oof_predictions(X_slow, X_fast, y)
                y_meta = np.asarray(y, dtype=float).ravel()[covered]
                self.alpha_ = self._fit_alpha_from_predictions(pslow_oof[covered], pfast_oof[covered], y_meta)

                self.slow_model.fit(X_slow, y)
                self.fast_model.fit(X_fast, y)

                if self.fusion_mode in {"meta_ridge", "meta_ridge_oof"}:
                    x_meta_oof = self._meta_features(pslow_oof[covered], pfast_oof[covered])
                    self.meta_scaler_ = StandardScaler()
                    x_meta_oof = self.meta_scaler_.fit_transform(x_meta_oof)
                    meta_model = Ridge(alpha=1.0)
                    meta_model.fit(x_meta_oof, y_meta)

                    alpha_score = r2_score(y_meta, self._alpha_predict(pslow_oof[covered], pfast_oof[covered]))
                    meta_score = r2_score(y_meta, meta_model.predict(x_meta_oof))
                    if self.fusion_mode == "meta_ridge":
                        self.fusion_warning_ = "meta_ridge now uses rigorous OOF stacking instead of in-sample stacking"

                    use_meta = False
                    if X_slow_val is not None and X_fast_val is not None and y_val is not None:
                        pred_slow_val = self.slow_model.predict(X_slow_val)
                        pred_fast_val = self.fast_model.predict(X_fast_val)
                        pred_alpha_val = self._alpha_predict(pred_slow_val, pred_fast_val)
                        x_meta_val = self.meta_scaler_.transform(self._meta_features(pred_slow_val, pred_fast_val))
                        pred_meta_val = meta_model.predict(x_meta_val)
                        alpha_score = r2_score(y_val, pred_alpha_val)
                        meta_score = r2_score(y_val, pred_meta_val)

                    if meta_score >= alpha_score + 1e-4:
                        self.meta_fusion_model_ = meta_model
                        self.effective_fusion_mode_ = "meta_ridge_oof"
                    else:
                        self.meta_scaler_ = None
                        self.effective_fusion_mode_ = "alpha_oof"
                        note = f"OOF meta fusion not selected (alpha_score={alpha_score:.4f}, meta_score={meta_score:.4f})"
                        self.fusion_warning_ = note if self.fusion_warning_ is None else f"{self.fusion_warning_}; {note}"
                else:
                    self.effective_fusion_mode_ = "alpha_oof"
            except Exception as exc:
                self.effective_fusion_mode_ = "alpha"
                self.fusion_warning_ = f"{self.fusion_mode} fallback to alpha: {exc}"
                self.slow_model.fit(X_slow, y)
                self.fast_model.fit(X_fast, y)
        else:
            # fusion_mode="alpha": use OOF on training data to compute alpha
            # (avoids validation leakage that would occur if alpha were tuned
            # on the same validation set used for final evaluation)
            if self.alpha == "auto":
                try:
                    pslow_oof, pfast_oof, covered = self._collect_oof_predictions(
                        X_slow, X_fast, y
                    )
                    self.alpha_ = self._fit_alpha_from_predictions(
                        pslow_oof[covered], pfast_oof[covered],
                        np.asarray(y, dtype=float).ravel()[covered],
                    )
                except Exception:
                    # Fallback: use 0.5 if OOF fails (e.g. too few samples)
                    self.alpha_ = 0.5
            elif isinstance(self.alpha, (int, float)):
                self.alpha_ = self.alpha
            self.slow_model.fit(X_slow, y)
            self.fast_model.fit(X_fast, y)

        # If meta_ridge_oof falls back, also use OOF alpha (no validation leakage).
        if self.fusion_mode in {"alpha_oof", "meta_ridge", "meta_ridge_oof"} and self.effective_fusion_mode_ == "alpha":
            if self.alpha == "auto":
                try:
                    pslow_oof, pfast_oof, covered = self._collect_oof_predictions(
                        X_slow, X_fast, y
                    )
                    self.alpha_ = self._fit_alpha_from_predictions(
                        pslow_oof[covered], pfast_oof[covered],
                        np.asarray(y, dtype=float).ravel()[covered],
                    )
                except Exception:
                    self.alpha_ = 0.5
            elif isinstance(self.alpha, (int, float)):
                self.alpha_ = self.alpha
        
        return self
    
    def predict(self, X_slow, X_fast):
        pred_slow = self.slow_model.predict(X_slow)
        pred_fast = self.fast_model.predict(X_fast)
        if self.effective_fusion_mode_ in {"meta_ridge", "meta_ridge_oof"} and self.meta_fusion_model_ is not None:
            X_meta = self._meta_features(pred_slow, pred_fast)
            if self.meta_scaler_ is not None:
                X_meta = self.meta_scaler_.transform(X_meta)
            return self.meta_fusion_model_.predict(X_meta)
        return self._alpha_predict(pred_slow, pred_fast)


# =============================================================================
# Full KSF-Net Pipeline
# =============================================================================
class KSFNet:
    """Complete KSF-Net pipeline.
    
    Parameters
    ----------
    kiv_indices : list of int
        Knowledge-informed variable indices.
    n_slow : int
        Number of slow features from SFA.
    n_fast : int
        Number of fast features from SFA.
    stability_threshold : float
        Threshold for stability selection.
    slow_model_type : str
        'ridge', 'bayesian_ridge'
    fast_model_type : str
        'histgbdt', 'lgbm', 'ridge'
    use_selection : bool
        Whether to use Module 1.
    use_sfa : bool
        Whether to use Module 2.
    use_dual : bool
        Whether to use dual-branch (Module 3).
    """
    
    def __init__(
        self,
        kiv_indices: List[int] = None,
        n_slow: int = 5,
        n_fast: int = 5,
        stability_threshold: float = 0.5,
        selector_mode: str = "hard_union",
        max_extra_ratio: float = 0.15,
        min_kiv_keep: int = 0,
        kiv_soft_quantile: float = 0.85,
        slow_model_type: str = "ridge",
        fast_model_type: str = "histgbdt",
        use_selection: bool = True,
        use_sfa: bool = True,
        use_dual: bool = True,
        fusion_mode: str = "alpha",
        fusion_oof_splits: int = 3,
        use_recursive_correction: bool = False,
        recursive_phi_clip: float = 0.95,
        recursive_adjust_sigma: float = 3.0,
        recursive_mode: str = "ar1",
        recursive_huber_delta: float = 2.0,
        recursive_ema_alpha: float = 0.3,
        # Hyperparameters for tuning
        ridge_alpha: float = 1.0,
        histgbdt_max_depth: int = 4,
        histgbdt_lr: float = 0.05,
        histgbdt_max_iter: int = 300,
        histgbdt_min_samples_leaf: int = 20,
        histgbdt_l2: float = 1.0,
        histgbdt_loss: str = "squared_error",
        random_state: int = SEED,
    ):
        self.kiv_indices = kiv_indices or []
        self.n_slow = n_slow
        self.n_fast = n_fast
        self.stability_threshold = stability_threshold
        self.selector_mode = selector_mode
        self.max_extra_ratio = max_extra_ratio
        self.min_kiv_keep = min_kiv_keep
        self.kiv_soft_quantile = kiv_soft_quantile
        self.slow_model_type = slow_model_type
        self.fast_model_type = fast_model_type
        self.use_selection = use_selection
        self.use_sfa = use_sfa
        self.use_dual = use_dual
        self.fusion_mode = fusion_mode
        self.fusion_oof_splits = fusion_oof_splits
        self.use_recursive_correction = use_recursive_correction
        self.recursive_phi_clip = recursive_phi_clip
        self.recursive_adjust_sigma = recursive_adjust_sigma
        self.recursive_mode = recursive_mode
        self.recursive_huber_delta = recursive_huber_delta
        self.recursive_ema_alpha = recursive_ema_alpha
        self.random_state = random_state
        
        # Tuning params
        self.ridge_alpha = ridge_alpha
        self.histgbdt_max_depth = histgbdt_max_depth
        self.histgbdt_lr = histgbdt_lr
        self.histgbdt_max_iter = histgbdt_max_iter
        self.histgbdt_min_samples_leaf = histgbdt_min_samples_leaf
        self.histgbdt_l2 = histgbdt_l2
        self.histgbdt_loss = histgbdt_loss

        # Components (fitted)
        self.selector_ = None
        self.sfa_ = None
        self.regressor_ = None
        self.scaler_ = None
        self.single_model_ = None  # for non-dual mode
        self.recursive_corrector_ = None
    
    def _make_slow_model(self):
        if self.slow_model_type == "ridge":
            return Ridge(alpha=self.ridge_alpha)
        elif self.slow_model_type == "bayesian_ridge":
            return BayesianRidge()
        elif self.slow_model_type == "histgbdt":
            return HistGradientBoostingRegressor(
                max_depth=max(2, self.histgbdt_max_depth - 1),
                learning_rate=self.histgbdt_lr,
                max_iter=self.histgbdt_max_iter,
                min_samples_leaf=self.histgbdt_min_samples_leaf,
                l2_regularization=self.histgbdt_l2,
                loss=self.histgbdt_loss,
                random_state=self.random_state,
            )
        else:
            return Ridge(alpha=self.ridge_alpha)
    
    def _make_fast_model(self):
        if self.fast_model_type == "histgbdt":
            return HistGradientBoostingRegressor(
                max_depth=self.histgbdt_max_depth,
                learning_rate=self.histgbdt_lr,
                max_iter=self.histgbdt_max_iter,
                min_samples_leaf=self.histgbdt_min_samples_leaf,
                l2_regularization=self.histgbdt_l2,
                loss=self.histgbdt_loss,
                random_state=self.random_state,
            )
        elif self.fast_model_type == "lgbm" and HAS_LGB:
            return lgb.LGBMRegressor(
                max_depth=self.histgbdt_max_depth,
                learning_rate=self.histgbdt_lr,
                n_estimators=self.histgbdt_max_iter,
                min_child_samples=self.histgbdt_min_samples_leaf,
                reg_lambda=self.histgbdt_l2,
                random_state=self.random_state,
                verbose=-1,
            )
        elif self.fast_model_type == "ridge":
            return Ridge(alpha=self.ridge_alpha)
        else:
            return HistGradientBoostingRegressor(
                max_depth=self.histgbdt_max_depth,
                learning_rate=self.histgbdt_lr,
                max_iter=self.histgbdt_max_iter,
                random_state=self.random_state,
            )
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Fit the full KSF-Net pipeline."""
        # Module 1: Selection
        if self.use_selection:
            self.selector_ = KnowledgeGuidedSelector(
                kiv_indices=self.kiv_indices,
                stability_threshold=self.stability_threshold,
                max_extra_features=15,
                alpha=0.01,
                selection_mode=self.selector_mode,
                max_extra_ratio=self.max_extra_ratio,
                min_kiv_keep=self.min_kiv_keep,
                kiv_soft_quantile=self.kiv_soft_quantile,
                random_state=self.random_state,
            )
            self.selector_.fit(X_train, y_train)
            X_train_sel = self.selector_.transform(X_train)
            X_val_sel = self.selector_.transform(X_val) if X_val is not None else None
        else:
            X_train_sel = X_train
            X_val_sel = X_val
        
        # Scale selected features
        self.scaler_ = StandardScaler()
        X_train_scaled = self.scaler_.fit_transform(X_train_sel)
        X_val_scaled = self.scaler_.transform(X_val_sel) if X_val_sel is not None else None
        
        # Module 2: SFA decomposition
        if self.use_sfa:
            n_feats = X_train_scaled.shape[1]
            n_slow = min(self.n_slow, n_feats // 2)
            n_fast = min(self.n_fast, n_feats - n_slow)
            
            self.sfa_ = SlowFeatureAnalysis(n_slow=n_slow, n_fast=n_fast)
            self.sfa_.fit(X_train_scaled)
            
            S_train_slow = self.sfa_.transform_slow(X_train_scaled)
            S_train_fast = self.sfa_.transform_fast(X_train_scaled)
            
            if X_val_scaled is not None:
                S_val_slow = self.sfa_.transform_slow(X_val_scaled)
                S_val_fast = self.sfa_.transform_fast(X_val_scaled)
            else:
                S_val_slow = S_val_fast = None
        else:
            # No SFA: use all features for both branches
            S_train_slow = X_train_scaled
            S_train_fast = X_train_scaled
            S_val_slow = X_val_scaled
            S_val_fast = X_val_scaled
        
        # Module 3: Regression
        if self.use_dual:
            self.regressor_ = DualBranchRegressor(
                slow_model=self._make_slow_model(),
                fast_model=self._make_fast_model(),
                alpha="auto",
                fusion_mode=self.fusion_mode,
                fusion_oof_splits=self.fusion_oof_splits,
            )
            self.regressor_.fit(
                S_train_slow, S_train_fast, y_train,
                S_val_slow, S_val_fast, y_val if y_val is not None else None,
            )
        else:
            # Single model on concatenated features
            if self.use_sfa:
                X_concat_train = np.hstack([S_train_slow, S_train_fast])
                X_concat_val = np.hstack([S_val_slow, S_val_fast]) if S_val_slow is not None else None
            else:
                X_concat_train = X_train_scaled
                X_concat_val = X_val_scaled
            
            self.single_model_ = self._make_fast_model()
            self.single_model_.fit(X_concat_train, y_train)

        # Optional recursive residual correction (fit on training residuals only).
        if self.use_recursive_correction:
            y_train_base = self._predict_base(X_train)
            self.recursive_corrector_ = RecursiveResidualCorrector(
                phi_clip=self.recursive_phi_clip,
                max_abs_adjust_sigma=self.recursive_adjust_sigma,
                mode=self.recursive_mode,
                huber_delta=self.recursive_huber_delta,
                ema_alpha=self.recursive_ema_alpha,
            ).fit(y_train, y_train_base)
        
        return self
    
    def _predict_base(self, X):
        """Predict from the core model stack without recursive correction."""
        if self.use_selection:
            X_sel = self.selector_.transform(X)
        else:
            X_sel = X
        
        X_scaled = self.scaler_.transform(X_sel)
        
        if self.use_dual:
            if self.use_sfa:
                S_slow = self.sfa_.transform_slow(X_scaled)
                S_fast = self.sfa_.transform_fast(X_scaled)
            else:
                S_slow = X_scaled
                S_fast = X_scaled
            return self.regressor_.predict(S_slow, S_fast)
        else:
            if self.use_sfa:
                S_slow = self.sfa_.transform_slow(X_scaled)
                S_fast = self.sfa_.transform_fast(X_scaled)
                X_concat = np.hstack([S_slow, S_fast])
            else:
                X_concat = X_scaled
            return self.single_model_.predict(X_concat)

    def predict(self, X):
        """Predict using fitted model; recursive mode uses open-loop updates."""
        y_base = self._predict_base(X)
        if self.use_recursive_correction and self.recursive_corrector_ is not None:
            return self.recursive_corrector_.apply(y_base, y_observed_for_update=None)
        return y_base

    def predict_causal(self, X, y_observed_for_update, feedback_delay: int = 1):
        """Causal recursive prediction using delayed observed y for state updates."""
        y_base = self._predict_base(X)
        if self.use_recursive_correction and self.recursive_corrector_ is not None:
            return self.recursive_corrector_.apply(
                y_base,
                y_observed_for_update=y_observed_for_update,
                feedback_delay=feedback_delay,
            )
        return y_base
    
    def evaluate(self, X, y_true):
        """Evaluate using open-loop prediction (no target feedback)."""
        y_pred = self.predict(X)
        return {
            "r2": r2_score(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "nrmse": np.sqrt(mean_squared_error(y_true, y_pred)) / np.std(y_true),
        }

    def evaluate_causal(self, X, y_observed, feedback_delay=1):
        """Evaluate with causal delayed-feedback recursive correction."""
        y_pred = self.predict_causal(X, y_observed, feedback_delay=feedback_delay)
        return {
            "r2": r2_score(y_observed, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_observed, y_pred)),
            "nrmse": np.sqrt(mean_squared_error(y_observed, y_pred)) / np.std(y_observed),
        }


# =============================================================================
# Baseline configs and experiment runners (re-exported from experiments)
# =============================================================================
# These functions live in `experiments.py` since 2026-05-02
# (publish-cep-2026 branch). Re-exported here so the runner scripts
# and `python3 src/ksf_net.py --dataset {dow,fcc,both}` keep working
# unchanged.
#
# Important: this import is placed AFTER `class KSFNet` because
# experiments.py does `from ksf_net import KSFNet` at module scope,
# which would fail if the import sat at the top of this file.
#
# Test compatibility note: tests/test_ksf_cli_args.py monkeypatches
# `ksf_net.run_experiment_dow` and then calls `ksf_net.main()`. Because
# the names below are bound in this module's globals, the monkeypatch
# rebinds them and `main()` (defined further down) resolves the patched
# version through normal global lookup.
from experiments import (  # noqa: F401, E402
    HEAVY_BASELINES,
    QUICK_BASELINE_KEEP,
    STANDARD_BASELINE_KEEP,
    get_baseline_configs,
    _truncate_param_grid,
    prepare_baseline_configs,
    resolve_n_random,
    tune_model_cv,
    _save_results_checkpoint,
    run_experiment_dow,
    run_experiment_fcc,
)



# =============================================================================
# Main CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="KSF-Net Experiments")
    parser.add_argument("--dataset", choices=["dow", "fcc", "both"], default="both")
    parser.add_argument("--quick", action="store_true", help="Quick mode (small baseline suite + fewer tuning iterations)")
    parser.add_argument("--no-baselines", action="store_true", help="Skip baseline models")
    parser.add_argument(
        "--include-heavy-baselines",
        action="store_true",
        help="Include RandomForest/ExtraTrees/XGBoost/LightGBM in baseline tuning (slow).",
    )
    parser.add_argument(
        "--n-random",
        type=int,
        default=None,
        help="Override RandomizedSearchCV n_iter for baseline tuning.",
    )
    parser.add_argument("--lags", type=int, default=5, help="Number of lags for Dow (default: 5)")
    parser.add_argument("--window", type=int, default=10, help="Window size for FCC (default: 10)")
    parser.add_argument(
        "--fcc-kiv-recent",
        type=int,
        default=3,
        help="For FCC, keep KIV only in most recent k window steps (default: 3).",
    )
    parser.add_argument(
        "--selector-mode",
        choices=["hard_union", "soft_prior"],
        default="hard_union",
        help="Selection strategy for KIV-aware variable selection.",
    )
    parser.add_argument(
        "--max-extra-ratio",
        type=float,
        default=0.15,
        help="Max extra non-KIV ratio used by soft_prior selector mode.",
    )
    parser.add_argument(
        "--min-kiv-keep",
        type=int,
        default=0,
        help="Minimum number of KIV features retained in soft_prior mode.",
    )
    parser.add_argument(
        "--kiv-soft-quantile",
        type=float,
        default=0.85,
        help="Quantile used to assign soft KIV scores in soft_prior mode.",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=["alpha", "meta_ridge", "meta_ridge_oof"],
        default="alpha",
        help="Dual-branch fusion mode.",
    )
    parser.add_argument(
        "--fusion-oof-splits",
        type=int,
        default=3,
        help="Number of TimeSeriesSplit folds for meta_ridge_oof fusion.",
    )
    args = parser.parse_args()
    
    all_results = {}
    
    if args.dataset in ("dow", "both"):
        all_results["dow"] = run_experiment_dow(
            n_lags=args.lags,
            run_baselines=not args.no_baselines,
            quick_mode=args.quick,
            include_heavy_baselines=args.include_heavy_baselines,
            n_random_override=args.n_random,
            selector_mode=args.selector_mode,
            max_extra_ratio=args.max_extra_ratio,
            min_kiv_keep=args.min_kiv_keep,
            kiv_soft_quantile=args.kiv_soft_quantile,
            fusion_mode=args.fusion_mode,
            fusion_oof_splits=args.fusion_oof_splits,
        )
    
    if args.dataset in ("fcc", "both"):
        all_results["fcc"] = run_experiment_fcc(
            window_size=args.window,
            kiv_recent_steps=args.fcc_kiv_recent,
            run_baselines=not args.no_baselines,
            quick_mode=args.quick,
            include_heavy_baselines=args.include_heavy_baselines,
            n_random_override=args.n_random,
            selector_mode=args.selector_mode,
            max_extra_ratio=args.max_extra_ratio,
            min_kiv_keep=args.min_kiv_keep,
            kiv_soft_quantile=args.kiv_soft_quantile,
            fusion_mode=args.fusion_mode,
            fusion_oof_splits=args.fusion_oof_splits,
        )
    
    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for dataset, res in all_results.items():
        print(f"\n--- {dataset.upper()} ---")
        metric_key = "r2" if "r2" in list(res.values())[0] else "test_r2"
        sorted_models = sorted(res.items(), key=lambda x: x[1].get(metric_key, -999), reverse=True)
        for rank, (name, m) in enumerate(sorted_models[:15], 1):
            r2_val = m.get(metric_key, m.get("test_r2", np.nan))
            print(f"  {rank:2d}. {name:30s}  R2={r2_val:.4f}")


if __name__ == "__main__":
    main()
