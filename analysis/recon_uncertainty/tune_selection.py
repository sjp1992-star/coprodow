#!/usr/bin/env python3
"""Which hyperparameters a self-tuning base (Huber or PLS) selects on each reconstruction's training
assays (rolling-origin CV inside make_base), and the static R2 it then reaches on that
reconstruction's validation assays.  Reads the Dow files and the schedules of make_alternatives.py.
usage: tune_selection.py [--base Huber|PLS] <alternatives_dir> <out.csv> [names...]
       (huber_alpha.csv: --base Huber, the default; pls_ncomp.csv: --base PLS)"""
import io
import os
import pickle
import sys
from contextlib import redirect_stdout

os.environ["SPARSE_LAB_TUNE_VERBOSE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import t4lib as L  # noqa: E402
import run_sparse_lab_dow as runner  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

args = sys.argv[1:]
BASE = "Huber"
if args and args[0] == "--base":
    BASE, args = args[1], args[2:]
adir, outcsv = args[0], args[1]
names = args[2:] or sorted(f[:-4] for f in os.listdir(adir) if f.endswith(".pkl"))
raw = L.load_raw()
rows = []
for nm in names:
    rec = pickle.load(open(os.path.join(adir, f"{nm}.pkl"), "rb"))
    d = L.matrices_from_frames(*L.frames_from_events(raw, rec["train"], rec["val"]))
    m = runner.make_base(BASE, 42, d["kiv_indices"])
    buf = io.StringIO()
    with redirect_stdout(buf), np.errstate(all="ignore"):
        m.fit(d["X_train"], d["y_train"])
    hw = m.model if hasattr(m, "model") else m
    inner = getattr(hw, "est", None) or getattr(hw, "model", None) or hw
    line = [x for x in buf.getvalue().splitlines() if f"tune {BASE}" in x]
    rows.append(dict(recon=nm, n_train=len(d["y_train"]), tune=line[-1] if line else "",
                     static_r2=r2_score(d["y_val"], m.predict(d["X_val"]))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(outcsv, index=False)
