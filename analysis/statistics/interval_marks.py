#!/usr/bin/env python3
"""Interval marks of the supplementary table of MSE reductions relative to persistence, per classical base and FCC
retention level over the ten masks, and of the nine-base mean.

usage: interval_marks.py <paired_effects.py output for FCC> <fcc_classical_ext_all10_10masks_fullprec.csv> <out dir>
The point values are those of the table: the mean over the ten masks of 1 - (rmse_model/rmse_persistence)^2 per cell
of the full-precision CSV (analysis/revision_numbers/inputs/), printed to one decimal.  The intervals are the two-stage
95% percentile intervals of paired_effects.py (masks and blocks of three 144-record bins resampled jointly, B = 20,000,
mean_of_ratios) from the per-step predictions of the same run.  Stops if the two point estimates differ by more
than 1e-4 percentage points in any cell.  mark = "circ" when the interval contains zero.
"""
import sys

import pandas as pd

res, fullp, out = sys.argv[1], sys.argv[2], sys.argv[3]
CL = ["HistGBDT", "ExtraTrees", "XGBoost", "RandomForest", "PLS", "Huber", "Lasso", "ElasticNet", "Ridge"]
KEY = ["base_model", "seed", "param"]
d = pd.read_csv(fullp)
d = d[(d["mode"] == "ema_adaptive") & d.base_model.isin(CL) & (d.n_train_labels >= 200)].drop_duplicates(KEY).copy()
d["param"] = d["param"].astype(float)
d["skill"] = 100 * (1 - (d.arrc_rmse / d.persistence_rmse) ** 2)
if len(d) != 720:
    sys.exit(f"expected 720 cells (9 bases x 10 masks x 8 levels), found {len(d)}")
w_base = d.groupby(["base_model", "param"]).skill.mean().rename("skill_w").reset_index().rename(columns={"base_model": "base", "param": "ret"})
w_mean = d.groupby("param").skill.mean().rename("skill_w").reset_index().rename(columns={"param": "ret"})
w_mean["base"] = "Mean"
e = pd.read_csv(f"{res}/effects_vs_persistence_fcc.csv")
e = e[e.base.isin(CL)][["base", "ret", "skill", "skill_lo_two", "skill_hi_two"]]
p = pd.read_csv(f"{res}/panel_skill_fcc.csv")[["ret", "panel_skill", "panel_skill_lo_two", "panel_skill_hi_two"]]
p = p.rename(columns={"panel_skill": "skill", "panel_skill_lo_two": "skill_lo_two", "panel_skill_hi_two": "skill_hi_two"})
p["base"] = "Mean"
t = pd.concat([e, p], ignore_index=True)
for c in ("skill", "skill_lo_two", "skill_hi_two"):
    t[c] = 100 * t[c]
t = t.merge(pd.concat([w_base, w_mean], ignore_index=True), on=["base", "ret"], how="outer", validate="1:1")
if t.isna().any().any() or len(t) != 80:
    sys.exit("cells missing on one side")
dev = (t.skill - t.skill_w).abs().max()
if dev > 1e-4:
    sys.exit(f"paired_effects.py and the CSV differ by {dev:.2g} pp")
t["print_1dp"] = t.skill_w.map(lambda v: f"{v:.1f}")
t["contains_zero"] = (t.skill_lo_two <= 0) & (t.skill_hi_two >= 0)
t["mark"] = t.contains_zero.map({True: "circ", False: ""})
order = {b: i for i, b in enumerate(CL + ["Mean"])}
t = t.sort_values(["base", "ret"], key=lambda s: s.map(order) if s.name == "base" else -s).reset_index(drop=True)
t = t[["base", "ret", "skill_w", "print_1dp", "skill_lo_two", "skill_hi_two", "contains_zero", "mark", "skill"]]
t = t.rename(columns={"skill_w": "skill_pct_fullprec", "skill": "skill_pct_paired", "skill_lo_two": "lo_pct_two", "skill_hi_two": "hi_pct_two"})
import os
os.makedirs(out, exist_ok=True)
t.to_csv(f"{out}/fcc_skill_interval_marks.csv", index=False)
print(f"max |paired_effects - CSV| = {dev:.2g} pp; cells with an interval containing zero: {int(t.contains_zero.sum())} of {len(t)}")
print(t[t.contains_zero][["base", "ret", "print_1dp", "lo_pct_two", "hi_pct_two"]].round(1).to_string(index=False))
