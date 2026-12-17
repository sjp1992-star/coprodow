"""Cross-process recursion-gain analysis for the no-persistence reframe.

New framing (2026-06-23, persistence removed from the paper): the headline
comparison is between TWO configurations of our own deployed system --

    base alone (x -> y, trained on sparse labels)   vs
    base + recursive residual correction (ARRC)

so the reported quantity is the *recursion gain*

    recursion_gain = R2(base + ARRC) - R2(base alone)

computed at the canonical, pre-committed corrector mode `ema_adaptive`
(NOT best-of-modes, which would be an oracle peek).

persistence_r2 is retained ONLY as an internal sanity guardrail (printed,
flagged "INTERNAL"); it must NOT appear in any paper table or figure.

Label-starved cells (n_train_labels < MIN_LABELS) are excluded from the
headline aggregates -- with too few labels the base model is unstable and a
large negative base R2 inflates the gain meaninglessly -- and are counted
and reported separately so the truncation is never silent.

Inputs: the random-mask sweep CSVs produced by run_sparse_lab_sweep.py
(FCC) and run_sparse_lab_dow.py (Dow). Both share the raw sweep schema.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

CANON_MODE = "ema_adaptive"
MIN_LABELS = 200          # below this the base fit is label-starved (excluded from headline)


def _base_col(df: pd.DataFrame) -> str:
    for c in ("base_test_r2", "base_r2"):
        if c in df.columns:
            return c
    raise KeyError("no base R2 column (base_test_r2 / base_r2) in CSV")


def load(label: str, path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["mode"] == CANON_MODE].copy()
    bc = _base_col(df)
    df["dataset"] = label
    df["base"] = df[bc]
    df["arrc"] = df["arrc_r2"]
    df["recursion_gain"] = df["arrc"] - df["base"]
    df["pers_guard"] = df["persistence_r2"]
    df["starved"] = df["n_train_labels"] < MIN_LABELS
    keep = ["dataset", "base_model", "seed", "param", "n_train_labels",
            "base", "arrc", "recursion_gain", "pers_guard", "starved"]
    return df[keep]


def per_method(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[~df["starved"]]
    g = ok.groupby(["dataset", "base_model"]).agg(
        base=("base", "mean"),
        arrc=("arrc", "mean"),
        recursion_gain=("recursion_gain", "mean"),
        pers_guard=("pers_guard", "mean"),
        n_cells=("recursion_gain", "size"),
    ).round(3).reset_index().sort_values(["dataset", "recursion_gain"], ascending=[True, False])
    return g


def per_sparsity(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[~df["starved"]]
    # Exclude invalid bases (mean static fit < 0 on that process), matching the
    # valid-base set used for per_method spread and the sparsity figure: a broken
    # negative static base (KSF-Net on FCC) otherwise depresses the static anchor
    # and inflates the aggregate gain.
    ok = ok[ok.groupby(["dataset", "base_model"])["base"].transform("mean") >= 0]
    g = ok.groupby(["dataset", "param"]).agg(
        base=("base", "mean"),
        arrc=("arrc", "mean"),
        recursion_gain=("recursion_gain", "mean"),
        pers_guard=("pers_guard", "mean"),
        n_cells=("recursion_gain", "size"),
    ).round(3).reset_index().sort_values(["dataset", "param"], ascending=[True, False])
    return g


def starvation_report(df: pd.DataFrame) -> pd.DataFrame:
    s = df[df["starved"]]
    if s.empty:
        return pd.DataFrame()
    return (s.groupby(["dataset", "param"])
              .agg(n_rows=("base", "size"),
                   min_labels=("n_train_labels", "min"),
                   base_mean=("base", "mean"))
              .round(2).reset_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcc", default="results/sparse_lab/fcc_sparse_lab_classical.csv")
    ap.add_argument("--fcc-deep", default="results/sparse_lab/fcc_sparse_lab_deep.csv")
    ap.add_argument("--dow", default="results/sparse_lab/dow_real_cadence_classical.csv")
    ap.add_argument("--dow-deep", default="results/sparse_lab/dow_real_cadence_deep.csv")
    ap.add_argument("--out", default="results/sparse_lab/recursion_gain_summary.csv")
    a = ap.parse_args()

    frames = []
    if os.path.exists(a.fcc):
        frames.append(load("FCC", a.fcc))
    if os.path.exists(a.fcc_deep):
        frames.append(load("FCC", a.fcc_deep))      # deep bases, same FCC process
    if os.path.exists(a.dow):
        frames.append(load("Dow", a.dow))
    if os.path.exists(a.dow_deep):
        frames.append(load("Dow", a.dow_deep))       # deep bases, same Dow process
    if not frames:
        sys.exit("no input CSVs found")
    df = pd.concat(frames, ignore_index=True)

    pm = per_method(df)
    ps = per_sparsity(df)
    sr = starvation_report(df)

    pd.set_option("display.width", 200)
    print(f"canonical corrector mode = {CANON_MODE} | starvation cut = n_labels < {MIN_LABELS}\n")
    print("=== recursion gain by method (base alone vs base+ARRC; non-starved cells) ===")
    print(pm.to_string(index=False))
    print("\n  [pers_guard = INTERNAL sanity only, NOT for paper]\n")
    print("=== recursion gain by sparsity (retention %, mean over methods) ===")
    print(ps.to_string(index=False))
    if not sr.empty:
        print("\n=== label-starved cells EXCLUDED from headline (reported, not silent) ===")
        print(sr.to_string(index=False))

    pm.assign(view="by_method").to_csv(a.out, index=False)
    with open(a.out, "a") as fh:
        ps.assign(view="by_sparsity").to_csv(fh, index=False, header=False)
    print(f"\n[written] {a.out}")


if __name__ == "__main__":
    main()
