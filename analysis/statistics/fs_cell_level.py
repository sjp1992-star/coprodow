#!/usr/bin/env python3
"""FCC dense levels (20-50%): cell-level variable-selection effects, no time-block intervals.

At these levels the per-step replay of the tree bases is expensive, so the per-cell deployed R2 is
taken from fs_sweep.csv for HistGBDT, RandomForest and XGBoost (at 1-10% their replay by fs_replay.py
agrees with fs_sweep.csv to within 4e-4) and from the replay (fs_replay.py) for Ridge and ElasticNet.
For each level and selector: the five-base mean of dR2 = R2(selector) - R2(all features), paired on
the mask, and its range over the three masks.

usage: fs_cell_level.py --fs-csv fs_sweep.csv --replay CSV [CSV ...] --levels 20 30 50 --out DIR
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

FS_BASES = ["Ridge", "ElasticNet", "RandomForest", "XGBoost", "HistGBDT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs-csv", required=True)
    ap.add_argument("--replay", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", type=float, default=[20, 30, 50])
    ap.add_argument("--replay-bases", nargs="+", default=["Ridge", "ElasticNet"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fs = pd.read_csv(a.fs_csv)
    fs = fs[(fs.dataset == "FCC") & fs.param.astype(float).isin(a.levels) & fs.base_model.isin(FS_BASES)]
    fs = fs[~fs.base_model.isin(a.replay_bases)][["fs_method", "base_model", "seed", "param", "deployed_r2", "static_r2"]]
    fs["source"] = "fs_sweep.csv"
    rp = pd.concat([pd.read_csv(f) for f in a.replay], ignore_index=True)
    rp = rp[rp.param.astype(float).isin(a.levels) & rp.base_model.isin(a.replay_bases)]
    rp = rp[["fs_method", "base_model", "seed", "param", "deployed_r2", "static_r2"]].assign(source="replay")
    d = pd.concat([fs, rp], ignore_index=True)
    d["param"] = d.param.astype(float)
    ref = d[d.fs_method == "all"].set_index(["base_model", "seed", "param"])[["deployed_r2", "static_r2"]]
    x = d[d.fs_method != "all"].join(ref, on=["base_model", "seed", "param"], rsuffix="_all")
    x["d_dep"] = x.deployed_r2 - x.deployed_r2_all
    x["d_static"] = x.static_r2 - x.static_r2_all
    per_mask = x.groupby(["param", "fs_method", "seed"]).agg(d_dep=("d_dep", "mean"), d_static=("d_static", "mean"),
                                                            n_bases=("base_model", "nunique")).reset_index()
    out = per_mask.groupby(["param", "fs_method"]).agg(
        n_bases=("n_bases", "min"), n_masks=("seed", "nunique"), d_dep_mean5=("d_dep", "mean"),
        d_dep_mask_min=("d_dep", "min"), d_dep_mask_max=("d_dep", "max"), d_static_mean5=("d_static", "mean")).reset_index()
    out = out.rename(columns={"param": "ret", "fs_method": "selector"})
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "fs_effects_cell_level_fcc_dense.csv"), index=False)
    x.to_csv(os.path.join(a.out, "fs_cells_fcc_dense.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
