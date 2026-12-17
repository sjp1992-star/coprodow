"""Probe-backed tests for the changes of 2026-06-27:

- honest scoring: sparse_lab.honest_eval_mask must drop exactly the
  self-scored steps (src == t, only at D=0) and be all-True at D >= 1.
- OOF residuals: oof_residuals.oof_base_residuals must return an
  out-of-fold residual series whose variance EXCEEDS the in-sample residual
  variance for a base that memorises its training rows (the whole point of
  the fix). The wrong-direction case keeps the probe non-vacuous.
- alpha grid: the extended ema_adaptive grid must be able to select an
  alpha above the old 0.70 edge on a random-walk residual series.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arrc import RecursiveResidualCorrector  # noqa: E402
import sparse_lab as sl  # noqa: E402
from oof_residuals import oof_base_residuals  # noqa: E402


def _nn_fit_predict(Xtr, ytr, Xte):
    """1-nearest-neighbour regressor. In-sample (Xte is Xtr) it memorises ->
    ~zero residual; out-of-fold it makes real errors."""
    Xtr = np.asarray(Xtr, dtype=float)
    ytr = np.asarray(ytr, dtype=float).ravel()
    Xte = np.asarray(Xte, dtype=float)
    out = np.empty(len(Xte))
    for i in range(len(Xte)):
        out[i] = ytr[int(np.argmin(np.sum((Xtr - Xte[i]) ** 2, axis=1)))]
    return out


# ---------------------------------------------------------------------------
# honest_eval_mask
# ---------------------------------------------------------------------------
def test_honest_eval_mask_d0_drops_self_scored():
    mask = np.zeros(10, dtype=bool)
    mask[[2, 5, 8]] = True
    em = sl.honest_eval_mask(mask, 0, 10)
    src = sl.returned_source_index(mask, 0, 10)
    # At D=0 a lab point self-scores (src == t); those must be excluded.
    assert not em[2] and not em[5] and not em[8]
    assert em.sum() == 7
    assert np.array_equal(em, src < np.arange(10))


def test_honest_eval_mask_d_ge_1_is_all_true():
    mask = np.zeros(10, dtype=bool)
    mask[[2, 5, 8]] = True
    for D in (1, 2, 3):
        assert sl.honest_eval_mask(mask, D, 10).all()


# ---------------------------------------------------------------------------
# out-of-fold residuals
# ---------------------------------------------------------------------------
def test_oof_residual_variance_exceeds_insample():
    rng = np.random.default_rng(0)
    n = 360
    X = (np.linspace(0, 1, n).reshape(-1, 1) + rng.normal(0, 1e-3, (n, 1)))
    y = np.sin(6.0 * X.ravel()) + rng.normal(0, 0.1, n)

    insample_var = float(np.var(y - _nn_fit_predict(X, y, X)))
    y_oof, yb_oof = oof_base_residuals(_nn_fit_predict, X, y, n_splits=5)
    oof_var = float(np.var(y_oof - yb_oof))

    assert insample_var < 1e-9            # 1-NN memorises the training rows
    assert oof_var > 100 * (insample_var + 1e-12)   # OOF exposes the real error


def test_oof_covers_held_out_tail():
    rng = np.random.default_rng(1)
    n = 240
    X = np.linspace(0, 1, n).reshape(-1, 1)
    y = X.ravel() + rng.normal(0, 0.05, n)

    def _linfit(Xtr, ytr, Xte):                       # cheap, non-degenerate
        a = np.polyfit(np.asarray(Xtr).ravel(), np.asarray(ytr).ravel(), 1)
        return np.polyval(a, np.asarray(Xte).ravel())

    y_cov, yb = oof_base_residuals(_linfit, X, y, n_splits=5)
    assert len(y_cov) == len(yb)
    assert 0 < len(y_cov) <= n
    assert np.all(np.isfinite(yb))


# ---------------------------------------------------------------------------
# extended alpha grid
# ---------------------------------------------------------------------------
def test_ema_alpha_can_exceed_old_edge():
    rng = np.random.default_rng(2)
    # A random-walk residual series is best tracked by the latest value, so the
    # optimal EMA alpha sits at the responsive (high) end of the grid. Pre-2026-06-27
    # the grid topped out at 0.70; the extension must let the selector climb past it.
    r = np.cumsum(rng.normal(0.0, 1.0, 2000))
    c = RecursiveResidualCorrector(mode="ema_adaptive")
    alpha = c._select_ema_alpha(r)
    assert alpha > 0.7
