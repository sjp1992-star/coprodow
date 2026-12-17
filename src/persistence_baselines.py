"""Time-series-correct persistence baselines for the deployment-delay
soft-sensor setting.

Persistence-at-k predicts y_t with y_{t-k}, which is the most recent
lab value available at deployment time t. For the first k samples of a
deployment series, the "k samples ago" reference falls outside the
deployment series and into the training tail. The strict time-series
implementation respects this by stitching train tail to eval head; the
naive implementation uses eval[0] as a placeholder, which biases the
persistence R^2 upward (zero error at t=0 by construction).

Public:
  - persistence_at_k(y_eval, y_train, k): persistence prediction
  - persistence_plus_base_change(y_eval, y_base_eval, y_train, y_base_train, k):
      closed-form analogue of fixed ARRC at alpha=1, also stitched.
  - r2_persistence(y_eval, y_train, k): convenience wrapper.

All inputs are 1-D numpy arrays. y_train must be the chronological
prefix of y_eval (i.e., the lab series before the eval split started).
"""
from __future__ import annotations

import numpy as np


def _as_1d(x):
    return np.asarray(x, dtype=float).ravel()


def persistence_at_k(y_eval: np.ndarray, y_train: np.ndarray, k: int) -> np.ndarray:
    """Persistence prediction at delay k, stitched at the train/eval boundary.

    y_pred[t] = y_eval[t-k]            for t >= k
              = y_train[len(train)+t-k] for 0 <= t < k  (i.e. train tail)
              = y_train[0]              if even train is too short
    """
    y_eval = _as_1d(y_eval)
    y_train = _as_1d(y_train)
    out = np.empty_like(y_eval)
    n_train = len(y_train)
    for t in range(len(y_eval)):
        if t >= k:
            out[t] = y_eval[t - k]
        else:
            train_idx = n_train - k + t
            if train_idx >= 0:
                out[t] = y_train[train_idx]
            elif n_train > 0:
                out[t] = y_train[0]
            else:
                out[t] = y_eval[0]
    return out


def persistence_plus_base_change(
    y_eval: np.ndarray,
    y_base_eval: np.ndarray,
    y_train: np.ndarray,
    y_base_train: np.ndarray,
    k: int,
) -> np.ndarray:
    """Closed-form analogue of fixed ARRC at alpha=1 (no smoothing).

    y_pred[t] = y_eval[t-k] + (y_base_eval[t] - y_base_eval[t-k])

    For t < k the y_eval[t-k] term is replaced by the train tail
    (mirroring `persistence_at_k`) and y_base_eval[t-k] is replaced by
    y_base_train tail. If train arrays are too short, fall back to t=0
    of the eval series (matches the older naive convention as a last
    resort).
    """
    y_eval = _as_1d(y_eval)
    y_base_eval = _as_1d(y_base_eval)
    y_train = _as_1d(y_train)
    y_base_train = _as_1d(y_base_train)
    n_tr = min(len(y_train), len(y_base_train))
    out = np.empty_like(y_eval)
    for t in range(len(y_eval)):
        if t >= k:
            y_lag = y_eval[t - k]
            yb_lag = y_base_eval[t - k]
        else:
            train_idx = n_tr - k + t
            if train_idx >= 0:
                y_lag = y_train[train_idx]
                yb_lag = y_base_train[train_idx]
            elif n_tr > 0:
                y_lag = y_train[0]
                yb_lag = y_base_train[0]
            else:
                y_lag = y_eval[0]
                yb_lag = y_base_eval[0]
        out[t] = y_lag + (y_base_eval[t] - yb_lag)
    return out


def r2_persistence(y_eval: np.ndarray, y_train: np.ndarray, k: int) -> float:
    y_eval = _as_1d(y_eval)
    y_pred = persistence_at_k(y_eval, y_train, k)
    ss_res = float(np.sum((y_eval - y_pred) ** 2))
    ss_tot = float(np.sum((y_eval - y_eval.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
