#!/usr/bin/env python3
"""Compare a freshly reproduced sweep CSV against the canonical one.

This is the diff-then-promote gate: nothing produced by a reproduction run
should replace a canonical CSV until this script has printed PASS.

Usage
-----
    python3 reproduce/compare_to_canonical.py \
        --new results/repro/dow_real_cadence_classical.csv \
        --canonical results/sparse_lab/dow_real_cadence_classical.csv

    # prove the comparator can actually fail (planted-difference probe)
    python3 reproduce/compare_to_canonical.py --self-test

Exit code 0 = every compared column matches within tolerance and the row
sets are identical; 1 = otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Columns that identify a cell. The intersection with the actual file
# decides the merge key, so the same script works for the sweep CSVs, the
# feature-selection CSVs and the FE-ablation CSV.
KEY_CANDIDATES = [
    "dataset", "base_model", "model", "base", "fs_method", "consensus",
    "seed", "schedule", "param", "D_steps", "D_obs", "D_hours", "mode",
    "n_lags",
]

# Never compared: free-text / index columns.
SKIP_COLS = {"selected_idx", "selected_features"}


def _keys(new: pd.DataFrame, can: pd.DataFrame) -> list[str]:
    # Every shared identifier column is part of the key. Dropping the ones
    # that happen to be constant in this particular file would collapse
    # distinct cells together (that bit a partial re-run: with a single
    # seed, `seed` fell out of the key and rows merged many-to-many).
    keys = [c for c in KEY_CANDIDATES
            if c in new.columns and c in can.columns
            and not new[c].isna().all() and not can[c].isna().all()]
    if not keys:
        raise SystemExit("[FAIL] no shared key columns between the two files")
    return keys


def compare(new_path: Path, can_path: Path, tol: float, verbose: bool = True,
            subset: bool = False) -> bool:
    new = pd.read_csv(new_path)
    can = pd.read_csv(can_path)
    keys = _keys(new, can)

    # Round float keys so 10.0 == 10.0 after CSV round-trips.
    for df in (new, can):
        for k in keys:
            if pd.api.types.is_float_dtype(df[k]):
                df[k] = df[k].round(6)

    merged = new.merge(can, on=keys, suffixes=("_new", "_can"), how="outer",
                       indicator=True)
    only_new = int((merged["_merge"] == "left_only").sum())
    only_can = int((merged["_merge"] == "right_only").sum())
    both = merged[merged["_merge"] == "both"]

    num_cols = [c for c in new.columns
                if c not in keys and c not in SKIP_COLS
                and c in can.columns
                and pd.api.types.is_numeric_dtype(new[c])]

    # In subset mode (partial re-run / smoke test) canonical rows that were
    # not recomputed are expected; rows that exist ONLY in the new file are
    # still a failure.
    ok = only_new == 0 and (subset or only_can == 0)
    if verbose:
        print(f"  key columns      : {keys}")
        print(f"  rows new/canon   : {len(new)} / {len(can)}  matched {len(both)}"
              f"{'  [subset mode]' if subset else ''}")
        if only_new or only_can:
            tag = "[FAIL]" if not ok else "[info]"
            print(f"  {tag} rows only in new: {only_new}   only in canonical: {only_can}")

    worst = 0.0
    worst_col = ""
    for c in num_cols:
        d = (both[f"{c}_new"] - both[f"{c}_can"]).abs()
        d = d.replace([np.inf, -np.inf], np.nan).dropna()
        m = float(d.max()) if len(d) else 0.0
        if m > worst:
            worst, worst_col = m, c
        flag = "" if m <= tol else "   <-- EXCEEDS TOL"
        if verbose:
            print(f"    {c:24s} max|diff| = {m:.3e}{flag}")
        if m > tol:
            ok = False

    if verbose:
        print(f"  worst column     : {worst_col or '(none)'}  {worst:.3e}   tol={tol:.1e}")
        print(f"  VERDICT          : {'PASS' if ok else 'FAIL'}")
    return ok


def self_test(tol: float) -> bool:
    """Prove the comparator fails on a planted difference.

    Without this, a green PASS could just mean the comparator never looks at
    anything. Two probes: identical copy must PASS, one-cell perturbation
    must FAIL.
    """
    root = Path(__file__).resolve().parents[1]
    src = root / "results" / "sparse_lab" / "dow_real_cadence_classical.csv"
    if not src.exists():
        raise SystemExit(f"[self-test] canonical file missing: {src}")
    tmp = root / "results" / "repro" / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    clean = tmp / "clean.csv"
    df.to_csv(clean, index=False)
    print("[self-test 1/3] identical copy -> expect PASS")
    p1 = compare(clean, src, tol)

    lied = df.copy()
    lied.loc[0, "arrc_r2"] = float(lied.loc[0, "arrc_r2"]) + 0.01
    lie_path = tmp / "planted_value.csv"
    lied.to_csv(lie_path, index=False)
    print("[self-test 2/3] one arrc_r2 shifted by +0.01 -> expect FAIL")
    p2 = compare(lie_path, src, tol)

    dropped = df.iloc[1:].copy()
    drop_path = tmp / "planted_missing_row.csv"
    dropped.to_csv(drop_path, index=False)
    print("[self-test 3/3] one row deleted -> expect FAIL")
    p3 = compare(drop_path, src, tol)

    ok = p1 and (not p2) and (not p3)
    print(f"\n[self-test] comparator behaves correctly: {'YES' if ok else 'NO'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new")
    ap.add_argument("--canonical")
    ap.add_argument("--tol", type=float, default=1e-9,
                    help="max allowed absolute difference (default: bit-exact)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the planted-difference probes and exit")
    ap.add_argument("--subset", action="store_true",
                    help="the new file covers only part of the grid (partial "
                         "re-run): canonical-only rows are reported, not failed")
    a = ap.parse_args()

    if a.self_test:
        return 0 if self_test(a.tol) else 1
    if not (a.new and a.canonical):
        ap.error("--new and --canonical are required (or use --self-test)")
    print(f"[compare] new       = {a.new}")
    print(f"[compare] canonical = {a.canonical}")
    return 0 if compare(Path(a.new), Path(a.canonical), a.tol, subset=a.subset) else 1


if __name__ == "__main__":
    sys.exit(main())
