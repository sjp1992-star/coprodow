#!/usr/bin/env python3
"""Full-precision versions of the two FCC classical result CSVs, for Figure 5.

    python prep_fullprec_inputs.py <out dir> --fullprec CSV [--bundle DIR]

--fullprec is the full-precision run of the classical bases (fcc_classical_ext_all10_10masks_fullprec.csv: 10
classical bases x masks 42..132 x 8 retentions x 9 rules, schedule random_uniform, D = 0; 12 significant digits).
Persistence is the same masks at more digits; some cells of three bases come from refits that are not
bit-identical (KSF-Net and random forest on masks 42/52/62: static R2; Huber: the out-of-fold residuals, so
alpha-hat and the corrected R2).  This script keeps the rows and columns of results/sparse_lab/ and writes, for
every row, the full-precision values of

    ema_alpha, base_offline_r2, base_test_r2, persistence_r2, arrc_r2, arrc_rmse, persistence_rmse

recomputing arrc_minus_pers and base_minus_pers from them; L_eff_hours, D_hours and dense_online_pers_r2 stay as in
results/sparse_lab/ (they depend on the mask only).  Checks: every row has exactly one full-precision row with the
same (base_model, seed, schedule, retention, D_steps, mode); n_train_labels and n_eval are equal; persistence (a
property of the mask) agrees to 5 decimals in every row.  The manifest lists, per base and rule, how many rows
differ by more than 5-decimal rounding.

Outputs: fcc_sparse_lab_classical_fullprec.csv, fcc_mask_repeats_fullprec.csv, MANIFEST.md (input and output sha256).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["base_model", "seed", "schedule", "param", "D_steps", "mode"]
TAKE = ["ema_alpha", "base_offline_r2", "base_test_r2", "persistence_r2", "arrc_r2", "arrc_rmse", "persistence_rmse"]
ROUND_TOL = 5.0e-6 + 1e-9          # a 5-decimal value differs from the full-precision one by at most this
FILES = {"fcc_sparse_lab_classical.csv": "fcc_sparse_lab_classical_fullprec.csv",
         "fcc_mask_repeats.csv": "fcc_mask_repeats_fullprec.csv"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def convert(bundle_csv: Path, fp: pd.DataFrame):
    b = pd.read_csv(bundle_csv)
    cols = list(b.columns)
    b["_param"] = b["param"].astype(float)
    m = b.merge(fp, left_on=[k if k != "param" else "_param" for k in KEY], right_on=KEY, how="left",
                suffixes=("", "_fp"), validate="one_to_one", indicator=True)
    if (m["_merge"] != "both").any():
        raise SystemExit(f"{bundle_csv.name}: {(m['_merge'] != 'both').sum()} rows without a full-precision row")
    for c in ("n_train_labels", "n_eval"):
        if not (m[c] == m[f"{c}_fp"]).all():
            raise SystemExit(f"{bundle_csv.name}: {c} differs from the full-precision row (another mask?)")
    if (m["persistence_r2"] - m["persistence_r2_fp"]).abs().max() > ROUND_TOL:
        raise SystemExit(f"{bundle_csv.name}: persistence differs beyond rounding (another mask?)")
    off = pd.DataFrame({"base_model": m["base_model"], "mode": m["mode"]})
    off["alpha"] = (m["ema_alpha"] - m["ema_alpha_fp"]).abs() > 1e-12
    off["offline"] = (m["base_offline_r2"] - m["base_offline_r2_fp"]).abs() > 1e-9
    off["static"] = (m["base_test_r2"] - m["base_test_r2_fp"]).abs() > ROUND_TOL
    off["corrected"] = ((m["arrc_r2"] - m["arrc_r2_fp"]).abs() > ROUND_TOL) | \
                       ((m["arrc_rmse"] - m["arrc_rmse_fp"]).abs() > ROUND_TOL)
    off["any"] = off[["alpha", "offline", "static", "corrected"]].any(axis=1)
    out = b[cols].copy()
    for c in TAKE:
        out[c] = m[f"{c}_fp"].values
    out["arrc_minus_pers"] = out["arrc_r2"] - out["persistence_r2"]
    out["base_minus_pers"] = out["base_test_r2"] - out["persistence_r2"]
    return out, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fullprec", required=True)
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parents[2]), help="package root")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fp = pd.read_csv(a.fullprec)
    fp = fp[(fp.process == "fcc")].copy()
    fp["param"] = fp["param"].astype(float)
    if fp.duplicated(KEY).any():
        raise SystemExit("full-precision CSV has duplicate keys")
    md = ["# Full-precision FCC classical inputs (prep_fullprec_inputs.py)", "",
          f"- full-precision CSV: `{Path(a.fullprec).name}` sha256 `{sha(a.fullprec)}`"]
    tables = []
    for name, new in FILES.items():
        src = Path(a.bundle) / "results/sparse_lab" / name
        df, off = convert(src, fp)
        df.to_csv(out / new, index=False)
        md.append(f"- `results/sparse_lab/{name}` sha256 `{sha(src)}` ({len(df)} rows) -> `{new}` sha256 `{sha(out / new)}`")
        t = off.groupby(["base_model", "mode"])[["alpha", "offline", "static", "corrected", "any"]].sum()
        t = t[t["any"] > 0].astype(int)
        tables.append((name, len(off), int(off["any"].sum()), t))
    md += ["", "Rows whose values differ from results/sparse_lab/ by more than 5-decimal rounding (refits, not rounding);",
           "alpha = selected alpha-hat changed, offline / static / corrected = that R2 (or RMSE) changed:", ""]
    for name, n, k, t in tables:
        md += [f"## {name}: {k} of {n} rows", "", "```", t.to_string() if len(t) else "(none)", "```", ""]
    (out / "MANIFEST.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
