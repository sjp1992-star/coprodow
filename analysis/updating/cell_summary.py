#!/usr/bin/env python3
"""Per-cell settings and clean accuracy of the model-updating runs, without quantities in the units of the target.

Reads the rows.csv files written by updating_run.py and writes one row per cell (process, base, seed, feedback
density): the gain alpha_hat of the training-calibrated EMA, the number of PLS components chosen by
cross-validation (-1 for HistGBDT), the numbers of training labels, returned labels and scored steps, and the R^2
of the static base and of the static base with the EMA in the run without injected drift. make_updating_tables.py
compares the last two with the result files of the main sweeps (results/sparse_lab/).

usage (from the package root):
  python analysis/updating/cell_summary.py --rows MAIN/rows.csv [MORE/rows.csv ...] --out FILE.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

KEY = ["process", "base_model", "seed", "density"]
SETTINGS = ["D", "alpha", "k_cv", "n_lab_train", "n_returned", "n_eval"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in a.rows], ignore_index=True)
    sel = df[(df["scenario"] == "none") & df["method"].isin(["static", "ema"])
             & df["selected"].astype(str).isin(["True", "true", "1"])]
    out = []
    for key, g in sel.groupby(KEY, sort=True):
        row = dict(zip(KEY, key))
        for c in SETTINGS:
            v = g[c].unique()
            if len(v) != 1:
                raise SystemExit(f"{key}: {c} differs between rows ({v})")
            row[c] = v[0]
        for m in ("static", "ema"):
            r2 = g.loc[g["method"] == m, "r2"].unique()
            if len(r2) != 1:
                raise SystemExit(f"{key}: {len(r2)} distinct R2 values for {m}")
            row[f"r2_{m}"] = r2[0]
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(a.out, index=False)
    print(f"{a.out}: {len(res)} cells")


if __name__ == "__main__":
    main()
