#!/usr/bin/env python3
"""Static R2 of Huber and PLS with fixed hyperparameters on chosen reconstructions (full precision).

The canonical hyperparameters are Huber epsilon = 2.0, alpha = 1e4 and PLS with 3 components; on the
alternatives whose cross-validated selection differs (alt01 and alt02 in the run used for the paper)
Huber selects alpha = 1e2 and PLS 5 components.  Inputs standardised on the training assays (StandardScaler).

usage: fixed_hyper.py [--alternatives <dir>] <out.csv> <recon> [<recon> ...]
       (schedules written by make_alternatives.py; default dir results/repro/recon_uncertainty/alternatives)
The paper uses: fixed_hyper.py <out.csv> canonical alt01 alt02.  Reads the Dow files.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402

ARGS = sys.argv[1:]
ADIR = os.path.join(PKG, "results", "repro", "recon_uncertainty", "alternatives")
if ARGS and ARGS[0] == "--alternatives":
    ADIR, ARGS = ARGS[1], ARGS[2:]

raw = L.load_raw()
rows = []
for nm in ARGS[1:]:
    rec = pickle.load(open(os.path.join(ADIR, f"{nm}.pkl"), "rb"))
    d = L.matrices_from_frames(*L.frames_from_events(raw, rec["train"], rec["val"]))
    sc = StandardScaler().fit(np.asarray(d["X_train"], float))
    Xt, Xv = sc.transform(np.asarray(d["X_train"], float)), sc.transform(np.asarray(d["X_val"], float))
    yt, yv = np.asarray(d["y_train"], float), np.asarray(d["y_val"], float)
    with np.errstate(all="ignore"):
        for eps, al in ((2.0, 1e4), (1.35, 1e2), (2.0, 1e2)):
            p = HuberRegressor(epsilon=eps, alpha=al, max_iter=500).fit(Xt, yt).predict(Xv)
            rows.append(dict(recon=nm, model="Huber", setting=f"epsilon={eps:g}, alpha={al:g}",
                             canonical_setting=(eps, al) == (2.0, 1e4), static_r2=r2_score(yv, p)))
        for k in (3, 5):
            p = PLSRegression(n_components=k).fit(Xt, yt).predict(Xv).ravel()
            rows.append(dict(recon=nm, model="PLS", setting=f"n_components={k}",
                             canonical_setting=k == 3, static_r2=r2_score(yv, p)))
R = pd.DataFrame(rows)
can = R[R.recon == "canonical"].set_index(["model", "setting"]).static_r2
R["diff_vs_canonical_same_setting"] = [r.static_r2 - can.get((r.model, r.setting), np.nan) for r in R.itertuples()]
R.to_csv(ARGS[0], index=False, float_format="%.6f")
pd.set_option("display.width", 200)
print(R.to_string(index=False))
