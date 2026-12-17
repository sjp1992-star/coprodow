#!/usr/bin/env python3
"""Check the cached cells against the study's sparse-lab result CSVs.

For every cell npz in CACHE/{dow,fcc}/ the stored canonical numbers (static base R2,
persistence R2, training-calibrated EMA R2 and its alpha-hat) are compared with the
result CSVs:

  FCC  results/sparse_lab/fcc_sparse_lab_classical.csv   (random_uniform masks, D = 0)
  Dow  results/sparse_lab/dow_real_cadence_classical.csv (real cadence, L = 1, D = 1)

The CSVs are rounded to 5 decimals, so a cell reproduces the result files when every
|difference| <= 6e-6 and alpha-hat is the same grid value.

usage (from the package root):
  python analysis/correctors/rules_check_cells.py --cache DIR [--bases B ...] [--out FILE]
exit status 0 if every checked cell matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CSV = {"fcc": os.path.join(REPO, "results", "sparse_lab", "fcc_sparse_lab_classical.csv"),
       "dow": os.path.join(REPO, "results", "sparse_lab", "dow_real_cadence_classical.csv")}
TOL = 6e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bases", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="also write the table here (text)")
    a = ap.parse_args()
    lines, n_ok, n_bad, n_missing = [], 0, 0, 0
    hdr = (f"{'cell':32s} {'static':>9s} {'d_static':>9s} {'pers':>8s} {'d_pers':>9s} "
           f"{'ema':>8s} {'d_ema':>9s} {'a_hat':>5s} {'a_csv':>5s}  status")
    lines.append(hdr)
    for proc in ("dow", "fcc"):
        files = sorted(f for f in glob.glob(os.path.join(a.cache, proc, f"{proc}_*_*_*.npz"))
                       if not f.endswith("_meta.npz"))
        if not files:
            continue
        ref = pd.read_csv(CSV[proc])
        ref = ref[ref["mode"] == "ema_adaptive"]
        for f in files:
            _, base, seed, param = os.path.basename(f)[:-4].split("_", 3)
            if a.bases and base not in a.bases:
                continue
            q = ref[(ref.base_model == base) & (ref.seed == int(seed))]
            if proc == "fcc":
                q = q[(q.schedule == "random_uniform") & np.isclose(q.param.astype(float), float(param))]
            name = f"{proc}/{base}/{seed}/{param}"
            if len(q) != 1:
                lines.append(f"{name:32s} no unique canonical row ({len(q)})")
                n_missing += 1
                continue
            q = q.iloc[0]
            z = np.load(f)
            d_s = float(z["canon_base_r2"]) - q.base_test_r2
            d_p = float(z["canon_pers_r2"]) - q.persistence_r2
            d_a = float(z["canon_arrc_r2"]) - q.arrc_r2
            same_alpha = bool(np.isclose(float(z["canon_alpha"]), q.ema_alpha))
            ok = max(abs(d_s), abs(d_p), abs(d_a)) <= TOL and same_alpha
            n_ok += ok
            n_bad += not ok
            lines.append(f"{name:32s} {float(z['canon_base_r2']):9.5f} {d_s:+9.2e} {float(z['canon_pers_r2']):8.5f} "
                         f"{d_p:+9.2e} {float(z['canon_arrc_r2']):8.5f} {d_a:+9.2e} {float(z['canon_alpha']):5.2f} "
                         f"{q.ema_alpha:5.2f}  {'MATCH' if ok else 'DIFF'}")
    lines.append(f"summary: {n_ok} match, {n_bad} differ, {n_missing} without a canonical row (tolerance {TOL:g})")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
    return 0 if (n_bad == 0 and n_missing == 0 and n_ok > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
