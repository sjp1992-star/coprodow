#!/usr/bin/env python3
"""Variable-selection effects per process, paired against all features.

Cells come from fs_replay.py (fs{dow,fcc}_{method}-{base}_{seed}_{param}.npz).  For each
process and feedback density, each selector s and base b:
    dR2(s, b) = R2(s, b) - R2(all, b)   (deployed and static), paired on the same mask/seed
and the five-base mean.  Intervals: circular block bootstrap over time bins
(Dow one week, FCC three 144-record bins), same bins for every predictor; seeds/masks resampled in the
two-stage design.

usage: fs_effects.py --process dow --cache DIR --t dow_t_val.npy --out OUTDIR
       fs_effects.py --process fcc --cache DIR --out OUTDIR
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap_lib as T  # noqa: E402

SELECTORS = ["corr_topk", "mutual_info", "lasso", "stability", "tree_importance", "collinearity_prune",
             "prune_lasso", "kiv_stability"]
FS_BASES = ["Ridge", "ElasticNet", "RandomForest", "XGBoost", "HistGBDT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", choices=["dow", "fcc"], required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--t", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--rng", type=int, default=20261129)
    a = ap.parse_args()
    proc = "fs" + a.process
    y = np.load(os.path.join(a.cache, f"{proc}_yte.npy"), allow_pickle=False).astype(float)
    if a.process == "fcc":
        bin_idx, nb = T.fcc_bins(len(y)); L = a.L or 3
    else:
        bin_idx, nb = T.dow_bins(np.load(a.t, allow_pickle=False)); L = a.L or 1
    cells = T.load_cells([a.cache], proc, y, bin_idx, nb, keys=["static", "persistence", "ema_adaptive"])
    rows, mean_rows = [], []
    for ret in sorted({k[2] for k in cells}, reverse=True):
        rng = np.random.default_rng([a.rng, int(round(float(ret) * 1000))])   # one stream per level
        combos = sorted({k[0] for k in cells if k[2] == ret})
        panel = T.Panel(cells, ret, combos)
        M = panel.M
        C = T.cbb_counts(nb, L, a.B, rng)
        des = {"point": (np.ones((1, nb)), np.ones((1, M))),
               "blk": (C, T.replicate_weights(M, a.B, rng, "all")),
               "two": (C, T.replicate_weights(M, a.B, rng, "resample"))}
        res = {d: T.summarize_effects(panel, Cd, Wd) for d, (Cd, Wd) in des.items()}
        ix = {c: i for i, c in enumerate(panel.bases)}
        bases = [b for b in FS_BASES if f"all-{b}" in ix]
        for s in SELECTORS:
            pairs = [(ix[f"{s}-{b}"], ix[f"all-{b}"], b) for b in bases if f"{s}-{b}" in ix]
            if not pairs:
                continue
            for i, j, b in pairs:
                r = {"process": a.process, "ret": ret, "selector": s, "base": b, "n_rep": M}
                for kind, key in [("dep", "r2_m"), ("static", "r2_s")]:
                    r[f"d_{kind}"] = res["point"][key][0, i] - res["point"][key][0, j]
                    for d in ("blk", "two"):
                        lo, hi = T.pct(res[d][key][:, i] - res[d][key][:, j])
                        r[f"d_{kind}_lo_{d}"], r[f"d_{kind}_hi_{d}"] = lo, hi
                r["r2_all_dep"] = res["point"]["r2_m"][0, j]
                r["r2_sel_dep"] = res["point"]["r2_m"][0, i]
                rows.append(r)
            ii = [p[0] for p in pairs]; jj = [p[1] for p in pairs]
            mr = {"process": a.process, "ret": ret, "selector": s, "n_bases": len(pairs), "n_rep": M}
            for kind, key in [("dep", "r2_m"), ("static", "r2_s")]:
                pt = (res["point"][key][0, ii] - res["point"][key][0, jj]).mean()
                mr[f"d_{kind}_mean5"] = pt
                for d in ("blk", "two"):
                    dd = (res[d][key][:, ii] - res[d][key][:, jj]).mean(1)
                    mr[f"d_{kind}_mean5_lo_{d}"], mr[f"d_{kind}_mean5_hi_{d}"] = T.pct(dd)
            mean_rows.append(mr)
        print(f"[{a.process} ret={ret:g}] combos={len(panel.bases)} reps={M}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"fs_effects_{a.process}.csv"), index=False)
    pd.DataFrame(mean_rows).to_csv(os.path.join(a.out, f"fs_effects_mean5_{a.process}.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main()
