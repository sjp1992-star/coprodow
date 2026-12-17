#!/usr/bin/env python3
"""Per-step predictions of the variable-selection sweep, for the per-process effects of fs_effects.py.

Replays src/run_feature_selection_sweep.py cell by cell with the feature subsets it
recorded (column `selected_idx` of results/sparse_lab/feature_selection/fs_sweep.csv),
so no selector is re-run and the subsets are exactly the recorded ones.  For each row it
refits the base on the surviving training labels of those columns, fits the
ema_adaptive corrector on out-of-fold residuals (identical to _fit_eval), deploys, and
saves static / ema_adaptive / persistence on the deployment stream with the honest
evaluation mask.  Each cell's R2 is written next to the CSV's (columns d_deployed, d_static).
Writes only to --cache and --out; the cache holds the target series, so keep it private.

usage: fs_replay.py [--src src] --fs-csv <fs_sweep.csv> --dataset Dow|FCC --cache DIR --out CSV
                    [--methods ...] [--bases ...] [--params ...] [--seeds ...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="src", help="the study code")
    ap.add_argument("--fs-csv", required=True)
    ap.add_argument("--dataset", choices=["Dow", "FCC"], required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--bases", nargs="*", default=None)
    ap.add_argument("--params", nargs="*", type=float, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    from oof_residuals import oof_base_residuals
    from run_base_model_swap import load_dow, load_fcc
    from run_sparse_lab_dow import make_base as make_base_dow, build_masks as masks_dow
    from run_sparse_lab_sweep import make_base as make_base_fcc, build_masks as masks_fcc

    fs = pd.read_csv(a.fs_csv)
    fs = fs[fs.dataset == a.dataset]
    if a.methods: fs = fs[fs.fs_method.isin(a.methods)]
    if a.bases: fs = fs[fs.base_model.isin(a.bases)]
    if a.params: fs = fs[fs.param.astype(float).isin(a.params)]
    if a.seeds: fs = fs[fs.seed.isin(a.seeds)]
    if a.dataset == "Dow":
        data = load_dow(); Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
        make_base, build_masks, schedule, D = make_base_dow, masks_dow, "regular", 1
    else:
        data = load_fcc(); Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        make_base, build_masks, schedule, D = make_base_fcc, masks_fcc, "random_uniform", 0
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    os.makedirs(a.cache, exist_ok=True)
    np.save(os.path.join(a.cache, f"fs{a.dataset.lower()}_yte.npy"), yte)
    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        done = set(zip(prev.fs_method, prev.base_model, prev.seed, prev.param.astype(float)))
    header = os.path.exists(a.out)
    # cheapest first: sparse levels, linear bases
    fs = fs.assign(_p=fs.param.astype(float)).sort_values(["_p", "seed", "base_model", "fs_method"])
    t0 = time.time()
    mask_cache = {}
    for ci, r in enumerate(fs.itertuples(index=False), 1):
        key = (r.fs_method, r.base_model, int(r.seed), float(r.param))
        if key in done:
            continue
        ct = time.time()
        p = float(r.param) if a.dataset == "FCC" else int(r.param)
        mk = (int(r.seed), p)
        if mk not in mask_cache:
            mask_cache = {mk: build_masks(schedule, p, n_tr, n_te, int(r.seed))}
        mtr, mte = mask_cache[mk]
        tr_idx = np.flatnonzero(mtr)
        sel = np.array([int(v) for v in str(r.selected_idx).split()], dtype=int)
        cols = np.zeros(Xtr.shape[1], dtype=bool); cols[sel] = True
        Xtr_m, Xte_m = Xtr[:, cols], Xte[:, cols]
        with np.errstate(all="ignore"):
            model = make_base(r.base_model, int(r.seed), kiv)
            model.fit(Xtr_m[tr_idx], ytr[tr_idx])
            yb_te = np.asarray(model.predict(Xte_m), dtype=float)

            def _fp(X_tr, y_tr, X_te, _b=r.base_model, _s=int(r.seed), _k=kiv):
                m = make_base(_b, _s, _k); m.fit(X_tr, y_tr)
                return np.asarray(m.predict(X_te), dtype=float)
            y_oof, yb_oof = oof_base_residuals(_fp, Xtr_m[tr_idx], ytr[tr_idx], n_splits=5)
            c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=18.0)
            c.fit(y_oof, yb_oof)
            arrc = sl.sparse_arrc(yb_te, yte, mte, D, c)
        ev = sl.honest_eval_mask(mte, D, n_te)
        prior = float(ytr[tr_idx][-1])
        pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
        m_dep = sl._metrics(yte[ev], arrc[ev]); m_st = sl._metrics(yte[ev], yb_te[ev])
        m_p = sl._metrics(yte[ev], pers[ev])
        fn = f"fs{a.dataset.lower()}_{r.fs_method}-{r.base_model}_{int(r.seed)}_{float(r.param):g}.npz"
        np.savez_compressed(os.path.join(a.cache, fn), mte=mte, eval_mask=ev, static=yb_te.astype(np.float32),
                            ema_adaptive=arrc.astype(np.float32), persistence=pers.astype(np.float32), prior=prior)
        row = {"dataset": a.dataset, "fs_method": r.fs_method, "base_model": r.base_model, "seed": int(r.seed),
               "param": float(r.param), "n_selected": int(cols.sum()), "deployed_r2": round(m_dep["r2"], 5),
               "static_r2": round(m_st["r2"], 5), "persistence_r2": round(m_p["r2"], 5),
               "csv_deployed_r2": r.deployed_r2, "csv_static_r2": r.static_r2,
               "d_deployed": round(m_dep["r2"] - r.deployed_r2, 6), "d_static": round(m_st["r2"] - r.static_r2, 6),
               "ema_alpha": float(getattr(c, "ema_alpha", np.nan)), "sec": round(time.time() - ct, 1)}
        pd.DataFrame([row]).to_csv(a.out, mode="a", header=not header, index=False); header = True
        print(f"[ok {ci}/{len(fs)}] {a.dataset}/{r.fs_method}/{r.base_model}/s{r.seed}/p{r.param} "
              f"dep={m_dep['r2']:.4f} (csv {r.deployed_r2:.4f}, d={row['d_deployed']:+.1e}) {row['sec']}s", flush=True)
    print(f"[done] {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
