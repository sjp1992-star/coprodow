#!/usr/bin/env python3
"""Within-Dow feedback thinning for all 18 bases, from the cached full-pipeline predictions.

Same protocol as the HistGBDT thinning trace of the paper (every k-th validation
assay returns; base trained on all training assays; alpha-hat held at the value selected on
the training OOF residuals; scored on the assays that did not return), but evaluated with the
canonical operators (sparse_lab.sparse_persistence / sparse_arrc, D = 1 assay step) and for
every base x seed instead of the single HistGBDT seed-42 trace.

usage (from the package root): python analysis/correctors/dow_thinning_18.py WORK src
WORK/out/ holds dow_classical_ext.csv and dow_deep_ext.csv, WORK/cache/dow_classical/ and
WORK/cache/dow_deep/ the caches of ext_classical.py and ext_deep.py (Dow).  Writes
WORK/out/dow_thinning_18models.csv.
"""
import os
import sys
import numpy as np
import pandas as pd

E, SRC = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402

rows_csv = pd.concat([pd.read_csv(os.path.join(E, "out", f)) for f in ("dow_classical_ext.csv", "dow_deep_ext.csv")],
                     ignore_index=True)
y_cl = np.load(os.path.join(E, "cache", "dow_classical", "dow_yte.npy"))
y_dp = np.load(os.path.join(E, "cache", "dow_deep", "dowdeep_yte.npy"))
assert np.allclose(y_cl, y_dp)
y = y_cl
n = len(y)


def r2(a, b):
    return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)


out = []
for (base, seed), g in rows_csv.groupby(["base_model", "seed"]):
    sub = "dow_classical" if os.path.exists(os.path.join(E, "cache", "dow_classical", f"dow_{base}_{seed}_1.npz")) else "dow_deep"
    z = np.load(os.path.join(E, "cache", sub, f"dow_{base}_{seed}_1.npz"))
    yb = z["static"].astype(float)
    prior = float(z["prior"])
    ea = g[g["mode"] == "ema_adaptive"].iloc[0]
    for k in (1, 2, 3, 4, 6):
        keep = np.zeros(n, bool)
        keep[::k] = True
        ev = np.ones(n, bool) if k == 1 else ~keep
        pers = sl.sparse_persistence(y, keep, 1, prior_lab_value=prior)
        res = {"base_model": base, "seed": seed, "k": k, "n_eval": int(ev.sum()),
               "static_r2": r2(y[ev], yb[ev]), "persistence_r2": r2(y[ev], pers[ev])}
        for name, alpha in (("adaptive_held", float(ea.ema_alpha)), ("K0.83", 0.83), ("K0.74", 0.74)):
            c = RecursiveResidualCorrector(mode="ema", ema_alpha=alpha, max_abs_adjust_sigma=18.0)
            c.r0_, c.resid_std_ = float(ea.r0), float(ea.resid_std)
            p = sl.sparse_arrc(yb, y, keep, 1, c)
            res[f"{name}_r2"] = r2(y[ev], p[ev])
            res[f"{name}_skill"] = 1 - np.mean((y[ev] - p[ev]) ** 2) / np.mean((y[ev] - pers[ev]) ** 2)
        out.append(res)
df = pd.DataFrame(out)
df.to_csv(os.path.join(E, "out", "dow_thinning_18models.csv"), index=False)
pd.set_option("display.width", 200)
m = df.groupby(["base_model", "k"])[["persistence_r2", "adaptive_held_r2", "K0.83_r2", "adaptive_held_skill"]].mean()
hgb = m.loc["HistGBDT"]
print("HistGBDT (seed mean):"); print(hgb.round(4).to_string())
gap = df.groupby("k")[["persistence_r2"]].mean()
print("\npersistence by k:", gap.persistence_r2.round(4).to_dict())
wide = df.groupby(["base_model", "k"]).adaptive_held_skill.mean().unstack("k") * 100
print("\nMSE reduction vs persistence (%), adaptive alpha held, seed means:")
print(wide.sort_values(6, ascending=False).round(1).to_string())
c9 = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
print("\nclassical-9 mean skill % by k:", wide.loc[c9].mean().round(1).to_dict())
print("all-18 mean skill % by k:", wide.mean().round(1).to_dict(), " | bases beating persistence at k=6:",
      int((wide[6] > 0).sum()), "/", len(wide))
