#!/usr/bin/env python3
"""Causal feature-selection methods for the OBL feature-selection study
(2026-06-25).

Every selector is fit on the TRAINING (surviving-label) rows ONLY and
returns a boolean column mask. It never sees the evaluation rows -- the
runner enforces this by passing only X_train[tr_idx], y_train[tr_idx].

Question this study answers: once OBL bias correction is in place, does
variable selection (the feature engineering Qin et al. actually did, and
that the all-features benchmark skipped) still help deployed accuracy,
and does it restore robustness / interpretability for the collinear
lag-expanded feature matrix (Dow 264 dims = 44 vars x 6 lags; FCC 150 =
15 vars x 10 steps)?

Families: filter (corr, mutual_info), embedded (lasso, tree_importance),
stability (bootstrap ElasticNet), de-collinearise (collinearity_prune),
and two combos (prune+lasso, kiv+stability).
"""
from __future__ import annotations

import numpy as np


def _standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def _abs_corr_with_y(X, y):
    Xs = X - X.mean(axis=0)
    ys = y - y.mean()
    denom = np.linalg.norm(Xs, axis=0) * (np.linalg.norm(ys) + 1e-12) + 1e-12
    return np.abs(Xs.T @ ys) / denom


def _topk_mask(scores, k, d):
    k = int(max(1, min(k, d)))
    idx = np.argsort(-np.nan_to_num(scores))[:k]
    m = np.zeros(d, dtype=bool)
    m[idx] = True
    return m


def select_all(X, y, seed, **kw):
    return np.ones(X.shape[1], dtype=bool)


def select_corr(X, y, seed, k=None, **kw):
    return _topk_mask(_abs_corr_with_y(X, y), k, X.shape[1])


def select_mutual_info(X, y, seed, k=None, **kw):
    from sklearn.feature_selection import mutual_info_regression
    mi = mutual_info_regression(X, y, random_state=seed)
    return _topk_mask(mi, k, X.shape[1])


def select_lasso(X, y, seed, **kw):
    from sklearn.linear_model import LassoCV
    Xs = _standardize(X)
    m = LassoCV(cv=3, random_state=seed, n_jobs=-1, max_iter=5000).fit(Xs, y)
    mask = np.abs(m.coef_) > 1e-8
    if mask.sum() == 0:
        mask[int(np.argmax(np.abs(m.coef_)))] = True
    return mask


def select_tree(X, y, seed, k=None, **kw):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=120, min_samples_leaf=10,
                               n_jobs=-1, random_state=seed).fit(X, y)
    return _topk_mask(rf.feature_importances_, k, X.shape[1])


def select_stability(X, y, seed, n_boot=20, thresh=0.6, frac=0.6, **kw):
    from sklearn.linear_model import ElasticNet
    rng = np.random.RandomState(seed)
    Xs = _standardize(X)
    n, d = Xs.shape
    counts = np.zeros(d)
    sub = max(50, int(frac * n))
    for _ in range(n_boot):
        idx = rng.choice(n, size=min(sub, n), replace=False)
        en = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000)
        with np.errstate(all="ignore"):
            en.fit(Xs[idx], y[idx])
        counts += (np.abs(en.coef_) > 1e-8)
    freq = counts / n_boot
    mask = freq >= thresh
    if mask.sum() == 0:
        mask[int(np.argmax(freq))] = True
    return mask


def select_collinearity_prune(X, y, seed, r_thresh=0.95, **kw):
    """Greedy: walk features in order of |corr with y|; keep a feature only
    if it is not |corr|>r_thresh with any already-kept feature."""
    d = X.shape[1]
    C = np.nan_to_num(np.corrcoef(X, rowvar=False))
    if C.ndim == 0:
        return np.ones(d, dtype=bool)
    cy = _abs_corr_with_y(X, y)
    order = np.argsort(-cy)
    kept = []
    mask = np.zeros(d, dtype=bool)
    for j in order:
        if all(abs(C[j, kk]) <= r_thresh for kk in kept):
            kept.append(int(j))
            mask[j] = True
    return mask


def select_prune_lasso(X, y, seed, **kw):
    """Combo: de-collinearise, then L1-select within the survivors."""
    pm = select_collinearity_prune(X, y, seed)
    cols = np.flatnonzero(pm)
    sub = select_lasso(X[:, cols], y, seed)
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[cols[sub]] = True
    return mask


def select_kiv_stability(X, y, seed, kiv=None, **kw):
    """Combo (= KSF-Net's selector idea): domain KIV union bootstrap stability."""
    mask = select_stability(X, y, seed)
    if kiv:
        kiv = [i for i in kiv if 0 <= i < X.shape[1]]
        mask[kiv] = True
    return mask


_DISPATCH = {
    "all": select_all,
    "corr_topk": select_corr,
    "mutual_info": select_mutual_info,
    "lasso": select_lasso,
    "stability": select_stability,
    "tree_importance": select_tree,
    "collinearity_prune": select_collinearity_prune,
    "prune_lasso": select_prune_lasso,
    "kiv_stability": select_kiv_stability,
}

# methods that need an external k budget (matched to lasso count per cell)
NEEDS_K = {"corr_topk", "mutual_info", "tree_importance"}
ALL_METHODS = list(_DISPATCH)


def feature_select(method, X, y, seed, k=None, kiv=None):
    """Return a boolean column mask. X, y are TRAINING rows only."""
    fn = _DISPATCH[method]
    return fn(X, y, seed, k=k, kiv=kiv)
