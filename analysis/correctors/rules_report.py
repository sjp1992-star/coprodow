#!/usr/bin/env python3
"""Report: tables, age curves and block-bootstrap intervals from the rules_eval.py outputs.

All intervals are non-overlapping time-block bootstraps of the deployment axis
(FCC: 1-day blocks of 144 steps; Dow: 1-week blocks), resampling the same blocks
for every base, mask and rule (paired), B replicates, percentile 95% intervals.
They are conditional on the masks/seeds used and quantify test-period
uncertainty; mask-to-mask variability is reported separately where relevant.

usage: rules_report.py --out DIR [--B 2000]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

CLASSICAL9 = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
              "XGBoost", "HistGBDT"]
ALL10 = CLASSICAL9 + ["KSF-Net"]
NO_XGB8 = [b for b in CLASSICAL9 if b != "XGBoost"]          # sensitivity: XGBoost left out
BASE_SETS = (("classical9", CLASSICAL9), ("all10", ALL10), ("classical8_noXGB", NO_XGB8))
FCC_LEVELS = [50, 30, 20, 10, 5, 3, 2, 1]
KEY_RULES = ["static", "persistence", "mr_persistence", "mf_kalman", "ema_adaptive", "ema_held",
             "ema_schedmatch", "kalman_ou", "kalman_rw", "kalman_mse", "ema_decay", "rolling_W50", "rolling_W25", "rolling_W100", "rolling_W200",
             "rolling_Wall", "trigg_leach", "naive", "mean_bias", "ema", "ar1", "ar1_huber", "qin_obl",
             "constK_0.83", "constK_0.74"]
RULE_LABEL = {
    "static": "Static base (no correction)",
    "persistence": "Persistence (last returned value)",
    "mr_persistence": "Mean-reverting persistence (age baseline, model-free)",
    "mf_kalman": "Model-free OU Kalman on y",
    "ema_adaptive": "Training-calibrated EMA (headline)",
    "ema_held": "EMA, alpha-hat held at native value",
    "ema_schedmatch": "EMA, alpha selected for the deployed schedule on the dense OOF series",
    "ema_decay": "EMA whose correction relaxes to Delta0 with age (constant-gain OU filter)",
    "kalman_mse": "Time-stamped Kalman, OU bias, half-life and q/r chosen by holdout MSE",
    "kalman_ou": "Time-stamped Kalman, OU bias (age baseline, model-based)",
    "kalman_rw": "Time-stamped Kalman, random-walk bias",
    "rolling_W50": "EMA, alpha re-selected online (W=50, primary)",
    "rolling_W25": "EMA, alpha re-selected online (W=25)",
    "rolling_W100": "EMA, alpha re-selected online (W=100)",
    "rolling_W200": "EMA, alpha re-selected online (W=200)",
    "rolling_Wall": "EMA, alpha re-selected online (expanding)",
    "trigg_leach": "Trigg-Leach adaptive-gain EMA",
    "naive": "Naive (last residual)", "mean_bias": "Mean bias", "ema": "Fixed-alpha EMA (0.3)",
    "ar1": "AR(1)", "ar1_huber": "Huber AR(1)", "qin_obl": "Decreasing gain K=1/(n+1)",
    "constK_0.83": "Constant-gain OBL K=0.83", "constK_0.74": "Constant-gain OBL K=0.74",
}


def load_age(dirpath, pattern="*.npz"):
    """dict key -> (cnt[blocks,bins], sse[rules,blocks,bins], sy, syy), rules list, edges."""
    out = {}
    rules = edges = None
    for f in sorted(glob.glob(os.path.join(dirpath, pattern))):
        z = np.load(f, allow_pickle=False)
        name = os.path.basename(f)[:-4]
        out[name] = (z["cnt"].astype(float), z["sse"], z["sy"], z["syy"])
        rules = [str(r) for r in z["rules"]]
        edges = z["edges"]
    return out, rules, edges


def parse_key(name):
    # Base_seed_param_kK_pP[_nonret]
    parts = name.split("_")
    base, seed, param = parts[0], int(parts[1]), float(parts[2])
    k = int(parts[3][1:])
    ph = int(parts[4][1:])
    return base, seed, param, k, ph


def boot_weights(n_blocks, B, rng):
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=B).astype(float)


def r2_from(sse, cnt, sy, syy):
    """R2 over the pooled steps (sse, cnt, sy, syy already summed)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        var_n = syy - sy * sy / cnt
        return 1.0 - sse / var_n


def ci(x, axis=0):
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=axis)
    return lo, hi


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
def overall_tables(rows, process, groups, bases, rng, B, age_data, rules_all, out):
    """Deployed R2 per rule (mean over bases, band), skill vs persistence, paired CIs.

    groups: list of (label, filter on rows/age keys) -> each group averages over the
    cells it contains (bases x seeds/masks); for FCC one group per level and 'mean'.
    """
    recs = []
    deltas = []
    for (glabel, sel_keys) in groups:
        keys = [k for k in age_data if sel_keys(parse_key(k)) and parse_key(k)[0] in bases]
        if not keys:
            continue
        n_blocks = age_data[keys[0]][0].shape[0]
        W = boot_weights(n_blocks, B, rng)
        ri = {r: rules_all.index(r) for r in KEY_RULES}
        # per cell totals over age bins: cnt[b], sse[rule,b], sy[b], syy[b]
        C = np.stack([age_data[k][0].sum(axis=1) for k in keys])          # cells x blocks
        S = np.stack([age_data[k][1].sum(axis=2) for k in keys])          # cells x rules x blocks
        Y = np.stack([age_data[k][2].sum(axis=1) for k in keys])
        YY = np.stack([age_data[k][3].sum(axis=1) for k in keys])
        base_of = np.array([parse_key(k)[0] for k in keys])
        # point estimates
        c_ = C.sum(1); s_ = S.sum(2); y_ = Y.sum(1); yy_ = YY.sum(1)
        r2_cell = r2_from(s_, c_[:, None], y_[:, None], yy_[:, None])     # cells x rules
        mse_cell = s_ / c_[:, None]
        # bootstrap
        cB = W @ C.T                                                       # B x cells
        sB = np.einsum("bk,crk->bcr", W, S)
        yB = W @ Y.T
        yyB = W @ YY.T
        r2B = r2_from(sB, cB[:, :, None], yB[:, :, None], yyB[:, :, None])  # B x cells x rules
        mseB = sB / cB[:, :, None]

        def base_mean(a_cell):            # average over seeds/masks within base, then over bases
            ub = [b for b in bases if (base_of == b).any()]
            return np.stack([a_cell[..., base_of == b, :].mean(axis=-2) for b in ub], axis=-2).mean(axis=-2), ub

        r2_bm, ub = base_mean(r2_cell)
        r2B_bm, _ = base_mean(r2B)
        skill_cell = 1 - mse_cell / mse_cell[:, [ri["persistence"]]]
        skillB = 1 - mseB / mseB[:, :, [ri["persistence"]]]
        sk_bm, _ = base_mean(skill_cell)
        skB_bm, _ = base_mean(skillB)
        # per-base means (for the band)
        per_base_r2 = np.stack([r2_cell[base_of == b].mean(0) for b in ub])  # bases x rules
        for r in KEY_RULES:
            j = ri[r]
            lo, hi = ci(r2B_bm[:, j])
            slo, shi = ci(skB_bm[:, j])
            n_beat = int(np.sum(np.stack([skill_cell[base_of == b, j].mean() for b in ub]) > 0))
            recs.append({"process": process, "group": glabel, "rule": r, "label": RULE_LABEL[r],
                         "n_bases": len(ub), "n_cells": len(keys),
                         "r2_mean": r2_bm[j], "r2_ci_lo": lo, "r2_ci_hi": hi,
                         "r2_min": per_base_r2[:, j].min(), "r2_max": per_base_r2[:, j].max(),
                         "band": per_base_r2[:, j].max() - per_base_r2[:, j].min(),
                         "skill_mean": sk_bm[j], "skill_ci_lo": slo, "skill_ci_hi": shi,
                         "n_bases_beating_pers": n_beat})
        # paired differences against the headline EMA, and of age baselines vs persistence
        pairs = [(r, "ema_adaptive") for r in ["rolling_W50", "rolling_W25", "rolling_W100", "rolling_W200",
                                               "rolling_Wall", "trigg_leach", "kalman_ou", "kalman_rw",
                                               "constK_0.83", "constK_0.74", "ema_held",
                                               "ema_schedmatch", "ema_decay", "kalman_mse"]]
        pairs += [("kalman_ou", "ema_decay"), ("kalman_mse", "ema_decay"), ("kalman_mse", "kalman_ou"),
                  ("ema_schedmatch", "ema_held"), ("kalman_ou", "ema_schedmatch"), ("ema_decay", "ema_schedmatch")]
        # thinned Dow: the paper's thinning protocol holds alpha-hat at its native value, so the
        # thinned comparisons are also reported against ema_held
        pairs += [(r, "ema_held") for r in ["ema_decay", "kalman_ou", "kalman_rw", "rolling_W50", "rolling_Wall",
                                            "trigg_leach", "kalman_mse"]]
        pairs += [("ema_held", "mr_persistence")]
        # AR(1) residual rules (Section 3.6 of the paper) against the EMA and the age rules,
        # for the table of every rule by feedback gap
        pairs += [(r, v) for r in ("ar1", "ar1_huber") for v in ("ema_adaptive", "ema_held", "ema_decay", "kalman_ou")]
        # every rule against persistence as a paired R2 difference (the statistic of the other pairs),
        # so that a table of all rules can mark significance the same way as the paired table
        pairs += [(r, "persistence") for r in KEY_RULES
                  if r not in ("persistence", "mr_persistence", "mf_kalman")]
        pairs += [("mr_persistence", "persistence"), ("mf_kalman", "persistence"),
                  ("ema_adaptive", "mr_persistence"), ("kalman_ou", "mr_persistence"),
                  ("ema_adaptive", "mf_kalman")]
        for (a_, b_) in pairs:
            ja, jb = ri[a_], ri[b_]
            d = r2_bm[ja] - r2_bm[jb]
            dB = r2B_bm[:, ja] - r2B_bm[:, jb]
            lo, hi = ci(dB)
            per_base = np.stack([(r2_cell[base_of == b, ja] - r2_cell[base_of == b, jb]).mean() for b in ub])
            # relative MSE change, mean over bases
            rel = np.stack([(mse_cell[base_of == b, ja] / mse_cell[base_of == b, jb] - 1).mean() for b in ub]).mean()
            relB = np.stack([(mseB[:, base_of == b, ja] / mseB[:, base_of == b, jb] - 1).mean(1) for b in ub]).mean(0)
            rlo, rhi = ci(relB)
            deltas.append({"process": process, "group": glabel, "rule": a_, "vs": b_,
                           "d_r2_mean": d, "d_r2_ci_lo": lo, "d_r2_ci_hi": hi,
                           "d_r2_min_base": per_base.min(), "d_r2_max_base": per_base.max(),
                           "n_bases_better": int((per_base > 0).sum()), "n_bases": len(ub),
                           "rel_mse_change": rel, "rel_mse_ci_lo": rlo, "rel_mse_ci_hi": rhi,
                           "p_boot_le0": float(np.mean(dB <= 0))})
    return pd.DataFrame(recs), pd.DataFrame(deltas)


def age_curves(age_data, rules_all, edges, process, bases, sel_keys, rng, B, curve_rules, by=None):
    """Per age bin: n, nRMSE (pooled per base, mean over bases), skill vs persistence, CI."""
    keys = [k for k in age_data if sel_keys(parse_key(k)) and parse_key(k)[0] in bases]
    if not keys:
        return pd.DataFrame()
    n_blocks = age_data[keys[0]][0].shape[0]
    W = boot_weights(n_blocks, B, rng)
    ri = {r: rules_all.index(r) for r in curve_rules + ["persistence"]}
    base_of = np.array([parse_key(k)[0] for k in keys])
    ub = [b for b in bases if (base_of == b).any()]
    # pool cells within base: cnt[base, blocks, bins], sse[base, rules, blocks, bins]
    Cb = np.stack([np.sum([age_data[k][0] for k in keys if parse_key(k)[0] == b], axis=0) for b in ub])
    Sb = np.stack([np.sum([age_data[k][1] for k in keys if parse_key(k)[0] == b], axis=0) for b in ub])
    Yb = np.stack([np.sum([age_data[k][2] for k in keys if parse_key(k)[0] == b], axis=0) for b in ub])
    YYb = np.stack([np.sum([age_data[k][3] for k in keys if parse_key(k)[0] == b], axis=0) for b in ub])
    n_bins = Cb.shape[2]
    recs = []
    c_ = Cb.sum(1)                       # base x bins
    s_ = Sb.sum(2)                       # base x rules x bins
    cB = np.einsum("bk,nkg->bng", W, Cb)
    sB = np.einsum("bk,nrkg->bnrg", W, Sb)
    # target spread of the whole scored set (for nRMSE), per base pooled
    tot_c = Cb.sum((1, 2)); tot_y = Yb.sum((1, 2)); tot_yy = YYb.sum((1, 2))
    sd_y = np.sqrt(tot_yy / tot_c - (tot_y / tot_c) ** 2)
    for g in range(n_bins):
        lo_e = edges[g] if g < len(edges) - 1 else np.inf
        hi_e = edges[g + 1] if g < len(edges) - 1 else np.inf
        n_steps = int(c_[:, g].sum())
        if n_steps == 0:
            continue
        for r in curve_rules:
            j, jp = ri[r], ri["persistence"]
            with np.errstate(invalid="ignore", divide="ignore"):
                mse_b = s_[:, j, g] / c_[:, g]
                mse_p = s_[:, jp, g] / c_[:, g]
                skill = np.nanmean(1 - mse_b / mse_p)
                nrmse = np.nanmean(np.sqrt(mse_b) / sd_y)
                mseB_ = sB[:, :, j, g] / cB[:, :, g]
                msepB = sB[:, :, jp, g] / cB[:, :, g]
                skB = np.nanmean(1 - mseB_ / msepB, axis=1)
                nrB = np.nanmean(np.sqrt(mseB_) / sd_y[None, :], axis=1)
            slo, shi = ci(skB)
            nlo, nhi = ci(nrB)
            recs.append({"process": process, "by": by, "age_lo_h": lo_e, "age_hi_h": hi_e,
                         "bin": g, "n_steps": n_steps, "n_bases": len(ub), "rule": r,
                         "nrmse": nrmse, "nrmse_ci_lo": nlo, "nrmse_ci_hi": nhi,
                         "skill_vs_pers": skill, "skill_ci_lo": slo, "skill_ci_hi": shi})
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tabdir = os.path.join(a.out, "tables")
    os.makedirs(tabdir, exist_ok=True)
    all_overall, all_delta, all_age = [], [], []
    curve_rules = ["static", "persistence", "mr_persistence", "mf_kalman", "ema_adaptive", "ema_held", "kalman_ou",
                   "kalman_rw", "kalman_mse", "ema_decay", "rolling_W50", "naive", "qin_obl", "mean_bias", "constK_0.83"]

    # ---------------- Dow native cadence
    d_age, rules, edges = load_age(os.path.join(a.out, "agebins_dow"))
    if d_age:
        rows = pd.read_csv(os.path.join(a.out, "rows_dow.csv"))
        for bset, bl in BASE_SETS:
            o, d = overall_tables(rows, "dow", [("native", lambda k: k[3] == 1)], bl, rng, a.B,
                                  d_age, rules, a.out)
            o["bases"] = bset; d["bases"] = bset
            all_overall.append(o); all_delta.append(d)
        ac = age_curves(d_age, rules, edges, "dow", CLASSICAL9, lambda k: True, rng, a.B, curve_rules,
                        by="native")
        all_age.append(ac)

    # ---------------- Dow thinning (all assays scored; alpha re-selected)
    t_age, rules_t, edges_t = load_age(os.path.join(a.out, "agebins_dow_thin"))
    if t_age:
        t_age_all = {k: v for k, v in t_age.items() if not k.endswith("_nonret")}
        t_age_nr = {k[:-7]: v for k, v in t_age.items() if k.endswith("_nonret")}
        for bset, bl in BASE_SETS:
            groups = [(f"k{k}", (lambda kk, k=k: kk[3] == k)) for k in (1, 2, 3, 4, 6)]
            o, d = overall_tables(None, "dow_thin_all", groups, bl, rng, a.B, t_age_all, rules_t, a.out)
            o["bases"] = bset; d["bases"] = bset
            all_overall.append(o); all_delta.append(d)
            groups0 = [(f"k{k}", (lambda kk, k=k: kk[3] == k and kk[4] == 0)) for k in (1, 2, 3, 4, 6)]
            o, d = overall_tables(None, "dow_thin_nonret_phase0", groups0, bl, rng, a.B, t_age_nr, rules_t, a.out)
            o["bases"] = bset; d["bases"] = bset
            all_overall.append(o); all_delta.append(d)
        for k in (1, 2, 3, 4, 6):
            all_age.append(age_curves(t_age_all, rules_t, edges_t, "dow_thin", CLASSICAL9,
                                      (lambda kk, k=k: kk[3] == k), rng, a.B, curve_rules, by=f"k{k}"))
        all_age.append(age_curves(t_age_all, rules_t, edges_t, "dow_thin", CLASSICAL9, lambda kk: True,
                                  rng, a.B, curve_rules, by="pooled_k1-6"))

    # ---------------- FCC
    f_age, rules_f, edges_f = load_age(os.path.join(a.out, "agebins_fcc"))
    if f_age:
        levels = sorted({parse_key(k)[2] for k in f_age}, reverse=True)
        groups = [(f"{lv:g}%", (lambda kk, lv=lv: kk[2] == lv)) for lv in levels]
        for bset, bl in BASE_SETS:
            o, d = overall_tables(None, "fcc", groups, bl, rng, a.B, f_age, rules_f, a.out)
            o["bases"] = bset; d["bases"] = bset
            all_overall.append(o); all_delta.append(d)
        for lv in levels:
            all_age.append(age_curves(f_age, rules_f, edges_f, "fcc", CLASSICAL9,
                                      (lambda kk, lv=lv: kk[2] == lv), rng, a.B, curve_rules, by=f"{lv:g}%"))
        all_age.append(age_curves(f_age, rules_f, edges_f, "fcc", CLASSICAL9, lambda kk: True, rng, a.B,
                                  curve_rules, by="pooled_levels"))

    ov = pd.concat(all_overall, ignore_index=True) if all_overall else pd.DataFrame()
    de = pd.concat(all_delta, ignore_index=True) if all_delta else pd.DataFrame()
    ag = pd.concat(all_age, ignore_index=True) if all_age else pd.DataFrame()
    ov.to_csv(os.path.join(tabdir, "overall_by_rule.csv"), index=False)
    de.to_csv(os.path.join(tabdir, "paired_differences.csv"), index=False)
    ag.to_csv(os.path.join(tabdir, "age_curves.csv"), index=False)
    print(f"wrote {len(ov)} overall rows, {len(de)} paired rows, {len(ag)} age rows -> {tabdir}")


if __name__ == "__main__":
    sys.exit(main())
