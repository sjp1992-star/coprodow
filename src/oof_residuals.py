"""Out-of-fold (rolling-origin) base residuals for the recursive corrector.

The ARRC corrector must be calibrated on residuals the base model has NOT
seen during fitting. Fitting it on in-sample predictions understates the
residual magnitude (the base has partly memorised the training rows) and
optimistically biases the deployed correction (2026-06-27).
This module produces causal, out-of-fold base predictions over a time-ordered
training series so the corrector sees honest residuals.

Deliberately sklearn-free (numpy only) so the torch-first deep runners can
import it without the documented macOS sklearn-before-torch deadlock. Strictly
causal: every holdout block lies in the temporal future of its training data;
the series is NEVER shuffled.
"""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def oof_base_residuals(
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    min_fold: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling-origin out-of-fold base predictions over a time-ordered (X, y).

    ``fit_predict(X_tr, y_tr, X_te) -> yhat`` must fit a FRESH base on
    (X_tr, y_tr) and return predictions for X_te.

    Returns (y_cov, yb_oof) over the covered (held-out) indices:
      - n_splits >= 2: expanding-window scheme covering the last K blocks
        (fold i trains on everything strictly before block i and predicts it);
      - n_splits == 1 (or a series too short to split K ways): a single 70/30
        expanding split (one extra fit) -- used for the expensive deep bases.

    Falls back to in-sample only when the series is too short to hold out
    >= 5 points (rare; such cells are dropped by the harness MIN_LABELS filter
    anyway). The returned residual series y_cov - yb_oof is what the corrector
    is fitted on.
    """
    X = np.asarray(X)
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    k = int(n_splits)

    # shrink K so each holdout block keeps >= min_fold points
    while k > 1 and n // (k + 1) < min_fold:
        k -= 1

    if k < 2:
        cut = max(min_fold, int(0.7 * n))
        if n - cut < 5:                       # genuinely tiny -> honest fallback
            yb = np.asarray(fit_predict(X, y, X), dtype=float).ravel()
            return y, yb
        yb = np.asarray(fit_predict(X[:cut], y[:cut], X[cut:]), dtype=float).ravel()
        return y[cut:], yb

    fold = n // (k + 1)
    y_cov, yb_cov = [], []
    for i in range(1, k + 1):
        tr_end = i * fold
        te_end = (i + 1) * fold if i < k else n
        yb = np.asarray(fit_predict(X[:tr_end], y[:tr_end], X[tr_end:te_end]), dtype=float).ravel()
        y_cov.append(y[tr_end:te_end])
        yb_cov.append(yb)
    return np.concatenate(y_cov), np.concatenate(yb_cov)


__all__ = ["oof_base_residuals"]
