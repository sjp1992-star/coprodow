#!/usr/bin/env python3
"""Rounding ties: the recovery with a 1e-6 relative headroom on the rounding tolerance.

In the validation file some straight stretches of the interpolated column round to exact ties
(the true value sits on a half unit of the 6th s.f.).  The repository's collinearity certificate
(s <= 1e-9) then decides by numerical noise whether a straight piece can be extended, and can
split one straight stretch into several pieces with on-the-hour vertices.  Recovering with
tol_mult = 1 + 1e-6 removes that noise and nothing else; the training file (float32 slack) is
unaffected.  Writes <outdir>/tie_headroom.pkl in the format of make_alternatives.py and prints
which assays change.

usage: make_tie_case.py [<outdir>]      (default results/repro/recon_uncertainty/ties; reads the Dow files)
The printed list of changed assays holds Dow assay values, and so does tie_headroom.pkl: keep both local.
public_tables.py takes only the counts from the first two lines of the printout (make_tie_case.log).
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PKG, "results", "repro", "recon_uncertainty", "ties")
os.makedirs(OUT, exist_ok=True)
TOL = 1.0 + 1e-6
raw = L.load_raw()
rec = dict(name="tie_headroom", meta=dict(family="bound", tol_mult=TOL))
for name in ("train", "val"):
    r = raw[name]
    base = L.recover_with_pieces(r["t"], r["y"], r["float32"]).df
    et = L.recover_with_pieces(r["t"], r["y"], r["float32"], tol_mult=TOL)
    d = et.df[["t", "value", "kind"]].copy()
    rec[name] = d
    b = base[base.kind != "boundary"]
    a = d[d.kind != "boundary"]
    bt, at = set(np.round(b.t, 4)), set(np.round(a.t, 4))
    gone, new = sorted(bt - at), sorted(at - bt)
    print(f"{name}: assays {len(b)} -> {len(a)}; only canonical {len(gone)}, only tie_headroom {len(new)}")
    for lab, s, src in (("canonical only", gone, b), ("tie_headroom only", new, a)):
        for tt in s:
            row = src[np.isclose(src.t, tt, atol=1e-4)].iloc[0]
            print(f"   {lab:17s} t = {tt:10.4f} h  value {row.value:.6g}  kind {row.kind}")
with open(os.path.join(OUT, "tie_headroom.pkl"), "wb") as f:
    pickle.dump(rec, f)
print("wrote", os.path.join(OUT, "tie_headroom.pkl"))
