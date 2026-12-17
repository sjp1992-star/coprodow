"""Paired, time-block bootstrap effects on cached per-step predictions.

Inputs are the per-cell npz files written by analysis/correctors/ext_classical.py and ext_deep.py,
one file per (process, base, seed, retention):
  mte, eval_mask, static, persistence, ema_adaptive, obl_constK_0.83, obl_constK_0.74,
  qin_obl, naive, oof_resid, prior
All scores are computed on eval_mask (the honest evaluation mask), exactly as the
pipeline in src/ does.  Nothing here refits a model.

Design (see README.md of this folder):
  * Time axis cut into bins: FCC 144 ten-minute records, about one nominal day (the trailing
    partial bin is merged into the last full bin, 72 bins); Dow one week = 168 h of
    assay time (35 bins, the trailing partial week merged into the last one).
  * Circular block bootstrap over bins, block length L bins; the SAME resampled bins are
    used for every predictor, every base and every mask in a replicate, so all
    comparisons are paired and the shared test trajectory is kept.
  * Replicates (FCC masks, Dow seeds) are resampled with replacement in the two-stage
    version; replicate-to-replicate variation is also reported on its own.
  * Per bin we keep sums (SSE per predictor, n, sum y, sum y^2), so a replicate's MSE and
    R^2 (with the replicate's own SST) are exact functions of bin counts.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

PRED_KEYS = ["static", "persistence", "ema_adaptive", "obl_constK_0.83", "obl_constK_0.74",
             "qin_obl", "naive"]
CLASSICAL9 = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
              "XGBoost", "HistGBDT"]
HYBRID = ["KSF-Net"]
DEEP8 = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer", "LSTM", "BiLSTM", "GRU"]
FAMILY = {**{b: "classical" for b in CLASSICAL9}, **{b: "hybrid" for b in HYBRID},
          **{b: "deep" for b in DEEP8}}
FCC_STEPS_PER_DAY = 144
DOW_HOURS_PER_WEEK = 168.0


def parse_name(fn):
    """{proc}_{base}_{seed}_{ret}.npz -> (proc, base, seed, ret)."""
    b = os.path.basename(fn)[:-4].split("_")
    return b[0], "_".join(b[1:-2]), int(b[-2]), float(b[-1])


def fcc_bins(n, steps_per_bin=FCC_STEPS_PER_DAY):
    nb = n // steps_per_bin
    idx = np.minimum(np.arange(n) // steps_per_bin, nb - 1)
    return idx, nb


def dow_bins(t_hours, hours_per_bin=DOW_HOURS_PER_WEEK):
    t = np.asarray(t_hours, float)
    nb = int(np.floor((t[-1] - t[0]) / hours_per_bin))
    idx = np.minimum(np.floor((t - t[0]) / hours_per_bin).astype(int), nb - 1)
    return idx, nb


def load_cells(dirs, process, y, bin_idx, nb, bases=None, keys=PRED_KEYS, on_duplicate="error"):
    """Aggregate every cached cell into per-bin sums.

    Returns a dict keyed (base, seed, ret) -> {"n","sy","syy": (nb,), "sse": {key: (nb,)},
    "file": path}.  Also returns the per-step loss of ema_adaptive minus persistence
    for block-length diagnostics on request (not stored to keep memory small).
    """
    cells = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f"{process}_*.npz"))):
            proc, base, seed, ret = parse_name(f)
            if proc != process or (bases is not None and base not in bases):
                continue
            z = np.load(f, allow_pickle=False)
            ev = z["eval_mask"].astype(bool)
            bi = bin_idx[ev]
            ye = y[ev]
            rec = {"n": np.bincount(bi, minlength=nb).astype(float),
                   "sy": np.bincount(bi, weights=ye, minlength=nb),
                   "syy": np.bincount(bi, weights=ye * ye, minlength=nb),
                   "sse": {}, "file": f, "n_returned": int(z["mte"].sum())}
            for k in keys:
                if k in z.files:
                    e = ye - z[k][ev].astype(float)
                    rec["sse"][k] = np.bincount(bi, weights=e * e, minlength=nb)
            key = (base, seed, ret)
            if key in cells:
                if on_duplicate == "keep_first":
                    continue
                raise ValueError(f"duplicate cell {key}: {cells[key]['file']} and {f}")
            cells[key] = rec
    return cells


def step_losses(path, y, key_a="ema_adaptive", key_b="persistence"):
    """Per-step loss differential (sq. error of b minus a) on eval steps, in time order."""
    z = np.load(path, allow_pickle=False)
    ev = z["eval_mask"].astype(bool)
    ye = y[ev]
    return (ye - z[key_b][ev]) ** 2 - (ye - z[key_a][ev]) ** 2


def optimal_block_length(x):
    """Politis & White (2004) automatic block length, with the Patton, Politis & White
    (2009) correction; returns (b_stationary, b_circular) in units of observations."""
    x = np.asarray(x, float)
    n = len(x)
    eps = x - x.mean()
    b_max = np.ceil(min(3 * np.sqrt(n), n / 3))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    cv = 2 * np.sqrt(np.log10(n) / n)
    acv = np.zeros(m_max + 1)
    abs_acorr = np.zeros(m_max + 1)
    opt_m = None
    for i in range(m_max + 1):
        v1 = eps[i + 1:] @ eps[i + 1:]
        v2 = eps[: -(i + 1)] @ eps[: -(i + 1)]
        cross = eps[i:] @ eps[: n - i]
        acv[i] = cross / n
        abs_acorr[i] = abs(cross) / np.sqrt(v1 * v2) if v1 > 0 and v2 > 0 else 0.0
        if i >= kn and opt_m is None and np.all(abs_acorr[i - kn: i] < cv):
            opt_m = i - kn
    m = 2 * max(opt_m, 1) if opt_m is not None else m_max
    m = min(m, m_max)
    g = 0.0
    lr = acv[0]
    for k in range(1, m + 1):
        lam = 1.0 if k / m <= 0.5 else 2 * (1 - k / m)
        g += 2 * lam * k * acv[k]
        lr += 2 * lam * acv[k]
    if lr <= 0:
        return float(b_max), float(b_max)
    b_sb = ((2 * g ** 2) / (2 * lr ** 2)) ** (1 / 3) * n ** (1 / 3)
    b_cb = ((2 * g ** 2) / (4 / 3 * lr ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(b_sb, b_max)), float(min(b_cb, b_max))


def cbb_counts(nb, L, B, rng):
    """(B, nb) matrix: how often each bin enters each circular-block-bootstrap replicate."""
    K = int(np.ceil(nb / L))
    starts = rng.integers(0, nb, size=(B, K))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % nb
    idx = idx.reshape(B, K * L)[:, :nb]
    C = np.zeros((B, nb))
    rows = np.repeat(np.arange(B), nb)
    np.add.at(C, (rows, idx.ravel()), 1.0)
    return C


def replicate_weights(M, B, rng, mode):
    """(B, M) weights over replicates (masks / seeds), rows summing to M.
    mode: 'all' (every replicate once), 'resample' (multinomial), 'one' (one random)."""
    if mode == "all":
        return np.ones((B, M))
    if mode == "resample":
        return rng.multinomial(M, np.full(M, 1.0 / M), size=B).astype(float)
    if mode == "one":
        W = np.zeros((B, M))
        W[np.arange(B), rng.integers(0, M, size=B)] = float(M)
        return W
    raise ValueError(mode)


class Panel:
    """All cells of one (process, retention): bases x replicates x predictors, as bin sums.

    arrays: n, sy, syy -> (M, nb); sse[pred] -> (Nbase, M, nb) for model predictors;
    persistence is per replicate (identical across bases, checked).
    """

    def __init__(self, cells, ret, bases, seeds=None, preds=("ema_adaptive",)):
        sel = {k: v for k, v in cells.items() if k[2] == ret and k[0] in bases}
        if seeds is None:
            seeds = sorted({k[1] for k in sel})
        self.seeds = list(seeds)
        self.bases = [b for b in bases if all((b, s, ret) in sel for s in self.seeds)]
        missing = [b for b in bases if b not in self.bases]
        self.missing = missing
        self.ret = ret
        if not self.bases:
            raise ValueError(f"no complete base at ret={ret}")
        ref = sel[(self.bases[0], self.seeds[0], ret)]
        nb = len(ref["n"])
        M = len(self.seeds)
        self.n = np.zeros((M, nb)); self.sy = np.zeros((M, nb)); self.syy = np.zeros((M, nb))
        self.pers = np.zeros((M, nb))
        self.sse = {p: np.zeros((len(self.bases), M, nb)) for p in preds}
        self.static = np.zeros((len(self.bases), M, nb))
        for j, s in enumerate(self.seeds):
            r0 = sel[(self.bases[0], s, ret)]
            self.n[j], self.sy[j], self.syy[j] = r0["n"], r0["sy"], r0["syy"]
            self.pers[j] = r0["sse"]["persistence"]
            for i, b in enumerate(self.bases):
                r = sel[(b, s, ret)]
                if not (np.array_equal(r["n"], r0["n"]) and np.allclose(r["sse"]["persistence"], self.pers[j])):
                    raise ValueError(f"eval set / persistence differ across bases: {b} seed {s} ret {ret}")
                for p in preds:
                    self.sse[p][i, j] = r["sse"][p]
                self.static[i, j] = r["sse"]["static"]
        self.nb, self.M = nb, M

    # -- core: per-replicate resampled MSE / R2 ------------------------------------
    def stats(self, C, pred="ema_adaptive"):
        """C: (B, nb) bin counts.  Returns dict of arrays over (B, M) or (B, Nbase, M)."""
        n = C @ self.n.T                       # (B, M)
        sy = C @ self.sy.T
        syy = C @ self.syy.T
        sst = syy - sy ** 2 / n
        sse_p = C @ self.pers.T                # (B, M)
        sse_m = np.einsum("bk,imk->bim", C, self.sse[pred])  # (B, Nbase, M)
        sse_s = np.einsum("bk,imk->bim", C, self.static)
        return {"n": n, "sst": sst, "mse_p": sse_p / n, "mse_m": sse_m / n[:, None, :],
                "r2_p": 1 - sse_p / sst, "r2_m": 1 - sse_m / sst[:, None, :],
                "r2_s": 1 - sse_s / sst[:, None, :]}


# Skill against persistence. "ratio_of_means": 1 - mask-averaged MSE_model / mask-averaged MSE_persistence;
# the panel is 1 - (mean over bases of MSE_model) / MSE_persistence.  "mean_of_ratios" (the paper's definition):
# 1 - MSE_model / MSE_persistence in each mask, then the mean over masks (replicate-weighted in a
# bootstrap replicate); the panel is the mean of the per-base values.  The two coincide when persistence is the same
# in every replicate (Dow: one persistence series for all seeds).  paired_effects.py --skill-def sets this.
SKILL_DEF = "ratio_of_means"


def summarize_effects(panel, C, W, pred="ema_adaptive"):
    """Effects for one bootstrap design.  C: (B, nb) bin counts, W: (B, M) replicate weights.
    Returns dict name -> (B,) or (B, Nbase) arrays."""
    st = panel.stats(C, pred)
    M = panel.M
    w = W / M                                             # rows sum to 1
    mse_p = (st["mse_p"] * w).sum(1)                       # (B,)
    mse_m = (st["mse_m"] * w[:, None, :]).sum(2)          # (B, Nbase)
    r2_p = (st["r2_p"] * w).sum(1)
    r2_m = (st["r2_m"] * w[:, None, :]).sum(2)
    r2_s = (st["r2_s"] * w[:, None, :]).sum(2)
    if SKILL_DEF == "ratio_of_means":
        skill = 1 - mse_m / mse_p[:, None]                 # per base, vs persistence
        panel_skill = 1 - mse_m.mean(1) / mse_p            # mean-MSE classical base vs persistence
    elif SKILL_DEF == "mean_of_ratios":
        cell = 1 - st["mse_m"] / st["mse_p"][:, None, :]   # (B, Nbase, M): each mask's own ratio
        skill = (cell * w[:, None, :]).sum(2)              # mean over (resampled) masks
        panel_skill = skill.mean(1)                        # mean over bases
    else:
        raise ValueError(f"SKILL_DEF {SKILL_DEF!r}")
    out = {"mse_p": mse_p, "mse_m": mse_m, "r2_p": r2_p, "r2_m": r2_m, "r2_s": r2_s,
           "skill": skill,
           "dr2": r2_m - r2_p[:, None],
           "panel_skill": panel_skill,
           "panel_dr2": r2_m.mean(1) - r2_p}
    return out


def pct(a, q=(2.5, 97.5)):
    a = np.asarray(a, float)
    return np.nanpercentile(a, q[0], axis=0), np.nanpercentile(a, q[1], axis=0)


def subset_panel(panel, bins):
    """Copy of a Panel restricted to the given bin indices (for sub-period analyses)."""
    import copy
    q = copy.copy(panel)
    bins = np.asarray(bins)
    q.n, q.sy, q.syy, q.pers = panel.n[:, bins], panel.sy[:, bins], panel.syy[:, bins], panel.pers[:, bins]
    q.sse = {k: v[:, :, bins] for k, v in panel.sse.items()}
    q.static = panel.static[:, :, bins]
    q.nb = len(bins)
    return q
