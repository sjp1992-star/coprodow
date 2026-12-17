#!/usr/bin/env python3
"""Where the largest training target falls relative to the rolling-origin validation folds that Huber (3 folds)
and PLS (5 folds) use to select their hyperparameters, on every schedule of make_alternatives.py.

For each schedule: number of training assays n, the row of the largest training target, and for k = 3 and 5 the
fold that contains it and its distance (in rows) to the start and to the end of that fold.  Prints row positions
only (no assay values).  Reads the Dow files.

usage: fold_edge.py [<alternatives_dir> [<out.csv>]]
       (default dir: results/repro/recon_uncertainty/alternatives)
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import t4lib as L  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

ADIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PKG, "results", "repro", "recon_uncertainty", "alternatives")
raw = L.load_raw()
rows = []
names = sorted(f[:-4] for f in os.listdir(ADIR) if f.endswith(".pkl"))
for nm in names:
    rec = pickle.load(open(os.path.join(ADIR, f"{nm}.pkl"), "rb"))
    d = L.matrices_from_frames(*L.frames_from_events(raw, rec["train"], rec["val"]))
    y = np.asarray(d["y_train"], float); n = len(y); im = int(np.argmax(y))
    r = dict(recon=nm, n=n, row_max=im)
    for k in (3, 5):
        for i, (tr, te) in enumerate(TimeSeriesSplit(k).split(np.zeros((n, 1)))):
            if te[0] <= im <= te[-1]:
                r[f"fold{k}"] = i; r[f"dist_to_start{k}"] = im - te[0]; r[f"dist_to_end{k}"] = te[-1] - im
    rows.append(r)
df = pd.DataFrame(rows)
print(df.to_string())
if len(sys.argv) > 2:
    df.to_csv(sys.argv[2], index=False)
