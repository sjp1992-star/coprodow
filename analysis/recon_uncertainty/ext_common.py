"""Shared evaluation of one fitted canonical cell for the runs in this folder (run_models.py).

Given one fitted canonical cell (base predictions on the deployment stream, the OOF
residual series, the feedback mask and delay), evaluate:
  * the seven canonical correction modes, exactly as the released runners do
    (RecursiveResidualCorrector(mode, max_abs_adjust_sigma=18) fit on the OOF residuals);
  * constant-gain OBL as deployed by Qin et al. (2021): mode "ema" with alpha fixed at
    0.83 and 0.74, same OOF-fitted r0 / clip scale as the canonical ema;
  * persistence (sparse_lab.sparse_persistence, the canonical operator);
on the canonical honest evaluation mask, and return result rows plus the per-step
predictions of the key rules (for paired / bootstrap analyses later).
Nothing here changes how the canonical modes are computed.
"""
from __future__ import annotations

import numpy as np

ADJUST_SIGMA = 18.0
CANON_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
CONST_K = {"obl_constK_0.83": 0.83, "obl_constK_0.74": 0.74}
SAVE_PRED = ["ema_adaptive", "qin_obl", "obl_constK_0.83", "obl_constK_0.74", "naive"]


def fit_correctors(RecursiveResidualCorrector, y_oof, yb_oof):
    cs = {}
    with np.errstate(all="ignore"):
        for mode in CANON_MODES:
            c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
            c.fit(y_oof, yb_oof)
            cs[mode] = c
        for name, k in CONST_K.items():
            c = RecursiveResidualCorrector(mode="ema", ema_alpha=k, max_abs_adjust_sigma=ADJUST_SIGMA)
            c.fit(y_oof, yb_oof)
            cs[name] = c
    return cs


def _mse(a, b):
    return float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))


def evaluate(sl, yb_te, yte, mte, D, correctors, prior, keys):
    """Rows (one per rule) + dict of per-step predictions, on the honest eval mask."""
    n_te = len(yte)
    eval_mask = sl.honest_eval_mask(mte, D, n_te)
    pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
    yt = yte[eval_mask]
    m_pers = sl._metrics(yt, pers[eval_mask])
    m_base = sl._metrics(yt, yb_te[eval_mask])
    mse_p = _mse(yt, pers[eval_mask])
    preds = {"static": yb_te.astype(np.float32), "persistence": pers.astype(np.float32)}
    rows = []
    for mode, c in correctors.items():
        with np.errstate(all="ignore"):
            arrc = sl.sparse_arrc(yb_te, yte, mte, D, c)
        m = sl._metrics(yt, arrc[eval_mask])
        if mode in SAVE_PRED:
            preds[mode] = arrc.astype(np.float32)
        rows.append({**keys, "mode": mode, "D_steps": D,
                     "n_eval": int(eval_mask.sum()),
                     "ema_alpha": float(getattr(c, "ema_alpha", np.nan)),
                     "r0": float(c.r0_), "resid_std": float(c.resid_std_),
                     "base_test_r2": round(m_base["r2"], 5),
                     "persistence_r2": round(m_pers["r2"], 5),
                     "arrc_r2": round(m["r2"], 5),
                     "arrc_rmse": round(m["rmse"], 5),
                     "persistence_rmse": round(m_pers["rmse"], 5),
                     # relative MSE reduction vs persistence on the SAME eval steps
                     "skill_vs_pers": round(1.0 - _mse(yt, arrc[eval_mask]) / mse_p, 5),
                     "base_skill_vs_pers": round(1.0 - _mse(yt, yb_te[eval_mask]) / mse_p, 5)})
    return rows, preds, eval_mask
