#!/usr/bin/env python3
"""The scale-free summaries in tables/, written from the full outputs of run_all.sh.

The outputs of the runs hold Dow-derived values: assay values, value errors, RMSE and MAE in the units of the
target, per-assay predictions.  This script keeps only what can be shared: the same rows without those columns,
plus small derived files (the suspect-assay comparison without MAE, the evidence for the two suspect assays,
the rounding-tie counts).  Every column it writes is a time or gap in hours or minutes, a count, a share, an R^2,
an MSE reduction or ratio, a rank or rank correlation, a hyperparameter setting or gain, a seed, a flag, a ratio
of two assay values, or a z-score of a process input.  It stops if a column it does not know would be copied.

usage: public_tables.py --src OUT [--out DIR] [--<input> PATH ...]
       (OUT is the folder of run_all.sh; DIR defaults to OUT/tables.  Each input can be given explicitly, see
        --help; the defaults are the file names run_all.sh writes.)
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import pandas as pd

FILES = {   # option: path below --src (the layout of run_all.sh)
    "synthetic_reps": "synthetic/synthetic_reps.csv",
    "alt_meta": "alternatives/alternatives_meta.csv",
    "alt_summary": "alt_analysis/alt_summary.csv",
    "fixed_hyper": "alt_analysis/fixed_hyper.csv",
    "suspects_by_base": "suspects_analysis/suspects_by_base.csv",
    "suspects_runs": "suspects_runs/results.csv",
    "evidence_summary": "suspects_evidence/suspects_summary.csv",
    "evidence_log": "logs/suspects_evidence.log",
    "tie_log": "logs/make_tie_case.log",
    "tie_runs": "tie_runs/results.csv",
    "tie_summary": "ties/tie_summary.csv",
}
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default=None)
for k in FILES:
    ap.add_argument("--" + k.replace("_", "-"), dest=k, default=None)
a = ap.parse_args()
P = {k: getattr(a, k) or os.path.join(a.src, v) for k, v in FILES.items()}
OUT = a.out or os.path.join(a.src, "tables")
os.makedirs(OUT, exist_ok=True)


def write(df, name, allowed):
    """Write df after checking that every column is in the allowed list."""
    extra = [c for c in df.columns if c not in allowed]
    if extra:
        raise SystemExit(f"{name}: columns not in the list of scale-free columns: {extra}")
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"{name}: {len(df)} rows, {len(df.columns)} columns")


# ---- synthetic recovery check: without the value errors (dv_*, in the units of the target)
s = pd.read_csv(P["synthetic_reps"])
s = s.drop(columns=["dv_med", "dv_p99", "frac_dv_lt0005", "iso_dv_p99", "iso_dv_max", "close_dv_max"])
write(s, "synthetic_reps.csv", [
    "scenario", "split", "tol_mult", "collapse", "n_true", "n_rec", "n_match", "recall", "precision", "dt_med_min",
    "dt_p90_min", "dt_p99_min", "dt_max_min", "frac_dt_lt1min", "frac_dt_lt10min", "x_row_agree", "frac_close_flag",
    "iso_dt_p99_min", "iso_dt_max_min", "iso_frac_dt_lt1min", "iso_x_row_agree", "close_dt_med_min",
    "close_dt_max_min", "missed_flat", "missed_collinear", "missed_close", "missed_other", "missed_edge", "true_n",
    "true_per_day", "true_gap_med", "true_gap_p25", "true_gap_p75", "true_gap_mean", "true_frac_lt2h", "rec_n",
    "rec_per_day", "rec_gap_med", "rec_gap_p25", "rec_gap_p75", "rec_gap_mean", "rec_frac_lt2h", "dt_p90_on_grid",
    "n_on_grid", "dt_p90_straddle", "n_straddle", "interval_coverage", "interval_width_med_min",
    "interval_width_p95_min", "coverage_when_dt_gt1min", "n_dt_gt1min", "rep"])

# ---- alternative schedules: without the assay value range and value changes
m = pd.read_csv(P["alt_meta"])
m = m.drop(columns=[c for c in m.columns if re.search(r"_(vmin|vmax|dv_p99|dv_max)$", c)])
write(m, "alternatives_meta.csv", [c for c in m.columns if re.fullmatch(
    r"name|family|p_s|(train|val)_(n|per_day|gap_med|gap_p25|gap_p75|frac_lt2h|joint_slack|rows_exact|n_in_gap|"
    r"n_moved|n_reverted|n_hidden|n_hidden_flat|n_hidden_slope)|tol_mult", c)])
t = pd.read_csv(P["alt_summary"])
write(t, "alt_summary.csv", ["recon", "fam", "val_per_day", "train_per_day", "sg_med", "sg_p25", "sg_p75", "sg_lt2",
                             "sg_le1", "n_eval", "pers", "tau10", "tau9", "maxd9", "best", "n_beat10", "panel9",
                             "panel8", "skill_best", "below", "huber_sel", "pls_sel", "huber_static", "pls_static"]
      + [c for c in t.columns if c.startswith("dep_")] + ["flip"])
fh = pd.read_csv(P["fixed_hyper"])
write(fh, "fixed_hyper.csv", ["recon", "model", "setting", "canonical_setting", "static_r2",
                              "diff_vs_canonical_same_setting"])

# ---- suspect assay: R^2, MSE reductions, MAE ranks, calibrated gains, shares of the squared error
pb = pd.read_csv(P["suspects_by_base"])
keep = ["variant", "base_model", "n_eval", "base_test_r2", "arrc_r2", "persistence_r2", "skill_vs_pers",
        "base_skill_vs_pers"]
sh = pb[keep].copy()
sh["mae_rank"] = pb.groupby("variant")["arrc_mae"].rank(method="average")      # 1 = lowest deployed MAE
runs = pd.read_csv(P["suspects_runs"])
runs = runs[runs["mode"] == "ema_adaptive"]
alpha = runs.groupby(["variant", "base_model"])["ema_alpha"].mean()            # calibrated gain, mean over seeds
sh["ema_alpha_mean"] = [alpha.get((v, b), np.nan) for v, b in zip(sh.variant, sh.base_model)]
# share of each model's squared error that the retained assay causes: 1 - SSE(excluded) / SSE(retained), with
# SSE = (1 - R^2) * SST and SST = SSE(persistence) / (1 - R^2(persistence)); for persistence 1 - SSE ratio
h = pb[pb.variant == "headline"].set_index("base_model")
r = pb[pb.variant == "retain"].set_index("base_model")
for v in (h, r):
    if max(np.ptp(v.persistence_rmse), np.ptp(v.persistence_r2), np.ptp(v.n_eval)) > 1e-9:
        raise SystemExit("suspects_by_base.csv: persistence or the scored count differs between the bases")
sse_p = lambda v: float(v.n_eval.iloc[0] * v.persistence_rmse.iloc[0] ** 2)  # noqa: E731
sst = lambda v: sse_p(v) / (1.0 - float(v.persistence_r2.iloc[0]))          # noqa: E731
share = {b: 1.0 - (1.0 - h.loc[b, "arrc_r2"]) * sst(h) / ((1.0 - r.loc[b, "arrc_r2"]) * sst(r)) for b in h.index}
sh["sq_err_share"] = [share[b] if v == "retain" else np.nan for v, b in zip(sh.variant, sh.base_model)]
sh["persistence_sq_err_share"] = np.where(sh.variant == "retain", 1.0 - sse_p(h) / sse_p(r), np.nan)
write(sh, "suspects_by_base.csv", keep + ["mae_rank", "ema_alpha_mean", "sq_err_share", "persistence_sq_err_share"])

# ---- the two suspect assays: ratios, gaps, flags and input z-scores (no assay values, no predictions)
ev = pd.read_csv(P["evidence_summary"])
rows = []
for e in ev.itertuples():
    for q in ("ratio_to_train_max", "ratio_to_neighbours", "prev_gap_h", "next_gap_h", "max_abs_z_at_suspect"):
        rows.append(dict(quantity=q, timestamp=e.timestamp, value=float(getattr(e, q))))
    rows.append(dict(quantity="lag_features_complete", timestamp=e.timestamp, value=float(e.lag_features_complete)))
L = open(P["evidence_log"]).read()
zl = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) max\|z\| excl x39 = ([\d.]+) "
                r"\(validation percentile (\d+)\)$", L, re.M)
for ts, z, p in zl:
    rows += [dict(quantity="max_abs_z_excl_x39", timestamp=ts, value=float(z)),
             dict(quantity="validation_percentile_of_max_abs_z_excl_x39", timestamp=ts, value=float(p))]
mx = re.search(r"^x39 z in validation: median ([\d.]+), share > 3: ([\d.]+)$", L, re.M)
if len(zl) != 2 or mx is None:
    raise SystemExit("the z-score lines of suspects_evidence.py were not found in " + P["evidence_log"])
rows += [dict(quantity="x39_z_median_validation", timestamp="", value=float(mx.group(1))),
         dict(quantity="x39_share_z_above_3_validation", timestamp="", value=float(mx.group(2)))]
write(pd.DataFrame(rows), "suspects_evidence.csv", ["quantity", "timestamp", "value"])

# ---- rounding ties: counts (first two lines of the make_tie_case.py printout), scored assays, R^2 (no MAE)
T = open(P["tie_log"]).read()
cnt = re.findall(r"^(train|val): assays (\d+) -> (\d+); only canonical (\d+), only tie_headroom (\d+)$", T, re.M)
if [c[0] for c in cnt] != ["train", "val"]:
    raise SystemExit("the count lines of make_tie_case.py were not found in " + P["tie_log"])
tr = pd.read_csv(P["tie_runs"])
tr = tr[(tr["mode"] == "ema_adaptive") & (tr.variant == "headline") & (tr.seed == 42)]
if tr.groupby("recon").n_eval.nunique().max() != 1:
    raise SystemExit("tie runs: more than one count of scored assays per schedule")
scored = tr.groupby("recon").n_eval.first()
tc = pd.DataFrame([dict(split=sp, assays_canonical=int(n0), assays_tie=int(n1), only_canonical=int(o0),
                        only_tie=int(o1)) for sp, n0, n1, o0, o1 in cnt])
tc["scored_canonical"] = pd.array([pd.NA, int(scored["canonical"])], dtype="Int64")
tc["scored_tie"] = pd.array([pd.NA, int(scored["tie_headroom"])], dtype="Int64")
write(tc, "tie_counts.csv", list(tc.columns))
ts = pd.read_csv(P["tie_summary"]).drop(columns=["mae_canonical", "mae_tie", "d_mae"])
write(ts, "tie_summary.csv", ["base_model", "deployed_r2_canonical", "deployed_r2_tie", "static_r2_canonical",
                              "static_r2_tie", "d_deployed_r2", "beats_pers_canonical", "beats_pers_tie"])
print("scale-free summaries written to", OUT)
