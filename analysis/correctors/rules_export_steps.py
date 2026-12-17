#!/usr/bin/env python3
"""Export step-wise Dow predictions of every rule on the 628-assay common set.

For the paired intervals of analysis/statistics: for each cached Dow cell (rules_cells.py)
the canonical correctors and the other rules are rebuilt as in rules_eval.py (``predict_all``),
and the one-step-ahead prediction of every rule at every validation assay is
written out with the truth, the scoring mask and the returned-source bookkeeping,
so that any paired statistic can be recomputed from them.

One CSV per base model (rows = seeds x 628 validation assays), columns:
  base_model, seed, step      validation-assay index 0..627 (time order)
  t_h                         sample time in hours from the first validation assay
  week_block                  the bootstrap block of rules_report.py: floor(t_h / 168)
  y                           assay value
  scored                      honest_eval_mask (D = 1 assay): 1 for all 628 assays
  src                         index of the newest returned assay used at this step (-1: none yet;
                              then persistence/naive use the last training label)
  has_prev                    src >= 0 (the 627 assays "that have a previous label")
  age_h                       t_h minus the sample time of assay src (inf when src = -1)
  <rule> ...                  prediction of each rule (names as in rules_eval.RULES)

Before writing, the script checks that the recomputed training-calibrated EMA and
persistence reproduce the canonical numbers stored in the cell (|dR2| < 1e-12).

usage (from the package root):
  python analysis/correctors/rules_export_steps.py --cache DIR --out DIR [--bases HistGBDT ...]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rules_eval as ev  # noqa: E402


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", nargs="*", default=None, help="default: every cached Dow base")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.cache, "dow")
    meta = dict(np.load(os.path.join(cache, "dow_meta.npz")))
    yte, ytr = meta["yte"], meta["ytr"]
    n_te = len(yte)
    times_te = meta["t_val"].astype(float)
    t_h = times_te - times_te[0]
    week = (t_h // 168.0).astype(int)
    files = sorted(f for f in glob.glob(os.path.join(cache, "dow_*_*_*.npz")) if not f.endswith("_meta.npz"))
    per_base = {}
    for f in files:
        _, base, seed, param = os.path.basename(f)[:-4].split("_", 3)
        if a.bases and base not in a.bases:
            continue
        z = dict(np.load(f))
        yb_te, mte, tr_idx = z["yb_te"], z["mte"], z["tr_idx"]
        y_oof, yb_oof = z["y_oof"], z["yb_oof"]
        n_oof = len(y_oof)
        D = int(z["D"])
        t_oof = meta["t_train"][tr_idx][-n_oof:]
        t_lab = meta["t_train"][tr_idx]
        preds, src, age, fits = ev.predict_all(yb_te, yte, mte, D, times_te, y_oof, yb_oof, t_oof, ytr[tr_idx],
                                               t_lab, float(z["prior"]), np.full(n_te, np.inf))
        scored = ev.sl.honest_eval_mask(mte, D, n_te)
        d_a = abs(r2(yte[scored], preds["ema_adaptive"][scored]) - float(z["canon_arrc_r2"]))
        d_p = abs(r2(yte[scored], preds["persistence"][scored]) - float(z["canon_pers_r2"]))
        if max(d_a, d_p) > 1e-12:
            raise SystemExit(f"canonical mismatch in {f}: {d_a:.2e} {d_p:.2e}")
        df = pd.DataFrame({"base_model": base, "seed": int(seed), "step": np.arange(n_te), "t_h": t_h,
                           "week_block": week, "y": yte, "scored": scored.astype(int), "src": src,
                           "has_prev": (src >= 0).astype(int), "age_h": age})
        for name in ev.RULES:
            df[name] = preds[name]
        per_base.setdefault(base, []).append(df)
        print(f"[ok] {base}/{seed}: EMA {r2(yte[scored], preds['ema_adaptive'][scored]):.5f} "
              f"persistence {r2(yte[scored], preds['persistence'][scored]):.5f} (n = {int(scored.sum())})", flush=True)
    for base, dfs in per_base.items():
        path = os.path.join(a.out, f"dow_steps_{base}.csv")
        pd.concat(dfs, ignore_index=True).to_csv(path, index=False, float_format="%.10g")
        print("->", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
