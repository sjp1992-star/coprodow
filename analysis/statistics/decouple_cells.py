#!/usr/bin/env python3
"""Decoupling of training-label density from feedback density, rebuilt from the saved cells (no retraining).

The decoupling runs of the pipeline (run_sparse_lab_sweep.py --train-retention-fix 50 /
--feedback-retention-fix 50) differ from the joint sweep only in which saved pieces they
combine, because build_masks() draws the training and the deployment mask from separate
seeds (seed, seed+1000):
  X(p): base and corrector of the joint cell at 50%  (training mask at 50%, same seed),
        deployed with the joint cell's feedback mask at p.
  Y(p): base and corrector of the joint cell at p,
        deployed with the feedback mask of the joint cell at 50%.
The corrector is refitted from the saved OOF residual series (fit() reads residuals only),
deployment uses sparse_lab.sparse_arrc / sparse_persistence / honest_eval_mask, exactly as
the runner.  Writes per-step npz cells (fccX_*, fccY_*) in the cache layout of bootstrap_lib, and a
CSV of R2 per cell; with --check it compares masks 42/52/62 with the decoupling CSVs of results/sparse_lab.

usage: decouple_cells.py [--src src] --cache DIR [DIR ...] --y fcc_yte.npy
                         --out-cache DIR --out-csv CSV [--check results/sparse_lab]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

LEVELS = [50.0, 30.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="src", help="the study code")
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--bases", nargs="*", default=None)
    ap.add_argument("--check", default=None, help="results/sparse_lab (the decoupling CSVs)")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector

    yte = np.load(a.y, allow_pickle=False).astype(float)
    files = {}
    for d in a.cache:
        for f in sorted(glob.glob(os.path.join(d, "fcc_*.npz"))):
            b = os.path.basename(f)[:-4].split("_")
            base, seed, p = "_".join(b[1:-2]), int(b[-2]), float(b[-1])
            if a.bases and base not in a.bases:
                continue
            files.setdefault((base, seed, p), f)  # first cache wins
    os.makedirs(a.out_cache, exist_ok=True)
    np.save(os.path.join(a.out_cache, "fccX_yte.npy"), yte)
    np.save(os.path.join(a.out_cache, "fccY_yte.npy"), yte)

    def deploy(static, oof_resid, mte, prior):
        c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=18.0)
        r = np.asarray(oof_resid, dtype=float)
        c.fit(r, np.zeros_like(r))
        with np.errstate(all="ignore"):
            arrc = sl.sparse_arrc(np.asarray(static, dtype=float), yte, mte, 0, c)
        ev = sl.honest_eval_mask(mte, 0, len(yte))
        pers = sl.sparse_persistence(yte, mte, 0, prior_lab_value=prior)
        return arrc, pers, ev, float(c.ema_alpha)

    rows = []
    pairs = sorted({(b, s) for (b, s, _) in files})
    for base, seed in pairs:
        have = [p for p in LEVELS if (base, seed, p) in files]
        if 50.0 not in have:
            continue
        z50 = np.load(files[(base, seed, 50.0)], allow_pickle=False)
        for p in have:
            zp = np.load(files[(base, seed, p)], allow_pickle=False)
            ev_joint = zp["eval_mask"]
            r2_joint = sl._metrics(yte[ev_joint], zp["ema_adaptive"].astype(float)[ev_joint])["r2"]
            for sweep, (zb, zm) in {"X": (z50, zp), "Y": (zp, z50)}.items():
                arrc, pers, ev, alpha = deploy(zb["static"], zb["oof_resid"], zm["mte"], float(zb["prior"]))
                np.savez_compressed(os.path.join(a.out_cache, f"fcc{sweep}_{base}_{seed}_{p:g}.npz"),
                                    mte=zm["mte"], eval_mask=ev, static=zb["static"],
                                    ema_adaptive=arrc.astype(np.float32), persistence=pers.astype(np.float32),
                                    prior=float(zb["prior"]))
                m = sl._metrics(yte[ev], arrc[ev]); ms = sl._metrics(yte[ev], zb["static"].astype(float)[ev])
                mp = sl._metrics(yte[ev], pers[ev])
                rows.append({"sweep": sweep, "base_model": base, "seed": seed, "param": p,
                             "arrc_r2": m["r2"], "base_test_r2": ms["r2"], "persistence_r2": mp["r2"],
                             "ema_alpha": alpha, "joint_arrc_r2": r2_joint, "n_eval": int(ev.sum())})
        print(f"[ok] {base} seed {seed}: {len(have)} levels", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out_csv, index=False)
    print(f"{len(out)} rows -> {a.out_csv}")
    if a.check:
        for sweep, f in [("X", "fcc_decouple_trainfix50.csv"), ("Y", "fcc_decouple_feedfix50.csv")]:
            c = pd.read_csv(os.path.join(a.check, f))
            c = c[c["mode"] == "ema_adaptive"][["base_model", "seed", "param", "arrc_r2", "base_test_r2", "persistence_r2"]]
            m = out[out.sweep == sweep].merge(c, on=["base_model", "seed", "param"], suffixes=("", "_rel"))
            if m.empty:
                print(f"[check {sweep}] no overlap"); continue
            for col in ["arrc_r2", "base_test_r2", "persistence_r2"]:
                dd = (m[col] - m[col + "_rel"]).abs()
                print(f"[check {sweep}] {col}: n={len(m)} max|d|={dd.max():.2e} at "
                      f"{m.loc[dd.idxmax(), ['base_model', 'seed', 'param']].tolist()}")


if __name__ == "__main__":
    main()
