#!/usr/bin/env python3
"""Dig one layer deeper (2026-06-25): can a CONSENSUS feature set across
seeds be both stable AND accurate?

The persistent-but-unstable selectors (lasso, prune_lasso) match all-features
deployed accuracy with 8-14% of the features, but their selected SET changes
across seeds (Jaccard 0.29-0.42) -> "a compact model", not "the variables".
This script aggregates the 3 per-seed selections into a single FIXED set and
re-evaluates deployed accuracy with it:

  intersection : features picked by ALL 3 seeds (most stable, smallest)
  majority      : features picked by >=2 of 3 seeds
  union         : features picked by ANY seed (largest)

A consensus set is stable by construction (the same set for every seed). The
question is whether it keeps the deployed accuracy of the per-seed selection
and of all-features.

Reuses run_feature_selection_sweep machinery; NET-NEW output. Per-cell CSV.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_feature_selection_sweep as R

SWEEP_CSV = "results/sparse_lab/feature_selection/fs_sweep.csv"
OUT = "results/sparse_lab/feature_selection/fs_consensus.csv"
METHODS = ["lasso", "prune_lasso", "stability"]
SEEDS = [42, 52, 62]
KEY = ["dataset", "fs_method", "consensus", "base_model", "param"]


def parse_idx(s):
    s = str(s)
    return set(int(x) for x in s.split()) if s and s != "nan" else set()


def consensus_masks(sets, d):
    from collections import Counter
    cnt = Counter()
    for s in sets:
        cnt.update(s)
    inter = {i for i, c in cnt.items() if c == len(sets)}
    maj = {i for i, c in cnt.items() if c >= (len(sets) + 1) // 2 + (len(sets) % 2 == 0)}
    maj = {i for i, c in cnt.items() if c >= 2}  # >=2 of 3
    union = set(cnt)
    def m(idxset):
        a = np.zeros(d, dtype=bool)
        for i in idxset:
            if 0 <= i < d:
                a[i] = True
        return a
    return {"intersection": m(inter), "majority": m(maj), "union": m(union)}


def main():
    sweep = pd.read_csv(SWEEP_CSV)
    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        done = set(map(tuple, prev[KEY].astype(str).values.tolist()))
    header = os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    t0 = time.time()
    for dataset in ("Dow", "FCC"):
        loader, make_base, build_masks, schedule, params, D = R._env(dataset)
        data = loader()
        if dataset == "Dow":
            Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
        else:
            Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        kiv = data["kiv_indices"]
        n_tr, n_te = len(ytr), len(yte)
        d_feat = Xtr.shape[1]
        sub_ds = sweep[sweep["dataset"] == dataset]
        for param in params:
            for base in R.CLASSICAL:
                for method in METHODS:
                    g = sub_ds[(sub_ds["param"] == param) &
                               (sub_ds["base_model"] == base) &
                               (sub_ds["fs_method"] == method)]
                    if len(g) < len(SEEDS):
                        continue
                    sets = [parse_idx(g[g["seed"] == s]["selected_idx"].values[0])
                            for s in SEEDS if (g["seed"] == s).any()]
                    cmasks = consensus_masks(sets, d_feat)
                    # per-seed reference deployed for this method (from sweep)
                    ref_dep = float(g["deployed_r2"].mean())
                    all_dep = float(sub_ds[(sub_ds["param"] == param) &
                                           (sub_ds["base_model"] == base) &
                                           (sub_ds["fs_method"] == "all")]["deployed_r2"].mean())
                    for cname, mask in cmasks.items():
                        rk = (dataset, method, cname, base, str(param))
                        if tuple(map(str, rk)) in done:
                            continue
                        deps, stats_, nsel = [], [], int(mask.sum())
                        if nsel == 0:
                            continue
                        for seed in SEEDS:
                            mtr, mte = build_masks(schedule, param, n_tr, n_te, seed)
                            tr_idx = np.flatnonzero(mtr)
                            try:
                                res = R._fit_eval(dataset, make_base, Xtr[:, mask], Xte[:, mask],
                                                  ytr, yte, tr_idx, base, seed, kiv, D, mte)
                            except Exception as e:  # noqa: BLE001
                                print(f"[FAIL] {rk}: {type(e).__name__}: {e}", flush=True)
                                continue
                            deps.append(res["deployed_r2"]); stats_.append(res["static_r2"])
                        if not deps:
                            continue
                        row = {
                            "dataset": dataset, "fs_method": method, "consensus": cname,
                            "base_model": base, "param": param, "n_selected": nsel,
                            "n_features_total": d_feat,
                            "consensus_static_r2": round(float(np.mean(stats_)), 5),
                            "consensus_deployed_r2": round(float(np.mean(deps)), 5),
                            "perseed_method_deployed_r2": round(ref_dep, 5),
                            "all_deployed_r2": round(all_dep, 5),
                            "delta_vs_perseed": round(float(np.mean(deps)) - ref_dep, 5),
                            "delta_vs_all": round(float(np.mean(deps)) - all_dep, 5),
                        }
                        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not header, index=False)
                        header = True
                        done.add(tuple(map(str, rk)))
                        print(f"[ok] {dataset}/{method}/{cname}/{base}/p{param} nsel={nsel} "
                              f"dep={row['consensus_deployed_r2']:.3f} "
                              f"(vs all {row['delta_vs_all']:+.3f}, vs perseed {row['delta_vs_perseed']:+.3f})",
                              flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
