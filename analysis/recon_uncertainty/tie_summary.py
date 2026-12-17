#!/usr/bin/env python3
"""Tie check summary: tie_headroom vs canonical (same run, seed 42), and the same-run canonical
against the canonical row of the alternative-schedule runs, which must agree.

usage: tie_summary.py <tie runs results.csv> <alternative runs results.csv> <out.csv>
The output holds MAE in the units of the target (mae_* and d_mae columns): keep it local; public_tables.py
writes the shipped copy without them.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

R = pd.read_csv(sys.argv[1])
R = R[(R.variant == "headline") & (R.seed == 42) & (R["mode"] == "ema_adaptive")]
ref = pd.read_csv(sys.argv[2])
ref = ref[(ref.recon == "canonical") & (ref.variant == "headline") & (ref.seed == 42) & (ref["mode"] == "ema_adaptive")].set_index("base_model")
c = R[R.recon == "canonical"].set_index("base_model")
t = R[R.recon == "tie_headroom"].set_index("base_model")
bases = list(c.index)
chk = (c.loc[bases, "arrc_r2"] - ref.loc[bases, "arrc_r2"]).abs().max()
print(f"same-run canonical vs alternative-run canonical: max |d deployed R2| = {chk:.2e}")
out = pd.DataFrame({
    "deployed_r2_canonical": c.loc[bases, "arrc_r2"], "deployed_r2_tie": t.loc[bases, "arrc_r2"],
    "static_r2_canonical": c.loc[bases, "base_test_r2"], "static_r2_tie": t.loc[bases, "base_test_r2"],
    "mae_canonical": c.loc[bases, "arrc_mae"], "mae_tie": t.loc[bases, "arrc_mae"]})
out["d_deployed_r2"] = out.deployed_r2_tie - out.deployed_r2_canonical
out["d_mae"] = out.mae_tie - out.mae_canonical
out["beats_pers_canonical"] = c.loc[bases, "arrc_r2"] > c.loc[bases, "persistence_r2"]
out["beats_pers_tie"] = t.loc[bases, "arrc_r2"] > t.loc[bases, "persistence_r2"]
out.to_csv(sys.argv[3])
pd.set_option("display.width", 200)
print(out.round(4).to_string())
tau = kendalltau(out.deployed_r2_canonical, out.deployed_r2_tie).statistic
pc, pt = c.persistence_r2.iloc[0], t.persistence_r2.iloc[0]
best = lambda d: 1 - (1 - d.arrc_r2.max()) / (1 - d.persistence_r2.iloc[0])  # MSE reduction vs persistence
print(f"scored assays: canonical {int(c.n_eval.iloc[0])}, tie {int(t.n_eval.iloc[0])}")
print(f"persistence R2: canonical {pc:.4f}, tie {pt:.4f}")
print(f"max |d deployed R2| = {out.d_deployed_r2.abs().max():.4f} ({out.d_deployed_r2.abs().idxmax()}); "
      f"max |d MAE| = {out.d_mae.abs().max():.4f}; Kendall tau (deployed R2) = {tau:.2f}")
print(f"beat persistence: canonical {int(out.beats_pers_canonical.sum())}, tie {int(out.beats_pers_tie.sum())}")
print(f"best base MSE reduction vs persistence: canonical {best(c):.1%} ({c.arrc_r2.idxmax()}), "
      f"tie {best(t):.1%} ({t.arrc_r2.idxmax()})")
