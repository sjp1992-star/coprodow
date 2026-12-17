#!/usr/bin/env python3
"""Reconstruction manifest for the Dow assay schedule.

One row per recovered assay (run boundaries excluded): recovered time, feasible time
interval, the hourly input row the assay is paired with (and whether that row is ambiguous
inside the feasible interval), recovery kind, evidence flags, and whether the assay enters
the model set.  Two versions:
  manifest_full.csv     with assay values and feasible value ranges (internal: Dow data)
  manifest_release.csv  no values (times, intervals and flags only), for the code release
                        if the authors decide that derived times may be shared.
usage: build_manifest.py [<outdir> [<intervals_raw.csv>]]
       (defaults: results/recon/manifest, results/recon/intervals/intervals_raw.csv)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # release: recon/
import t4lib as L  # noqa: E402
from data_loaders import _add_dow_lags, _dow_hours, DOW_META_COLS  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "recon", "manifest")
INTERVALS = (sys.argv[2] if len(sys.argv) > 2
             else os.path.join(REPO, "results", "recon", "intervals", "intervals_raw.csv"))
os.makedirs(OUT, exist_ok=True)
raw = L.load_raw()
A = pd.read_csv(INTERVALS)
ets = {n: L.recover_with_pieces(raw[n]["t"], raw[n]["y"], raw[n]["float32"]) for n in ("train", "val")}
trd, vad = L.frames_from_events(raw, ets["train"].df, ets["val"].df)
D = L.matrices_from_frames(trd, vad)
feature_cols = [c for c in trd.columns if c not in ["timestamp", L.TARGET] + DOW_META_COLS]
train_max = float(np.nanmax(trd[L.TARGET].to_numpy(dtype=float)))

rows = []
for name, frame, n_model in (("train", trd, len(D["y_train"])), ("val", vad, len(D["y_val"]))):
    g = frame.copy()
    g["_grid_time_h"] = _dow_hours(g["timestamp"])
    X, names = _add_dow_lags(g, feature_cols, 5)
    assert names == D["feat_names"]
    lag_ok = X.notna().all(axis=1).to_numpy()
    y_ok = np.isfinite(frame[L.TARGET].to_numpy(dtype=float))
    in_model_row = lag_ok & y_ok
    assert in_model_row.sum() == n_model, (name, in_model_row.sum(), n_model)
    a = A[(A.split == name) & (A.kind_b == "vertex")].sort_values("t").reset_index(drop=True)
    t = raw[name]["t"]
    rr = np.clip(np.searchsorted(t, a.t.to_numpy() + 1e-6, side="right") - 1, 0, len(t) - 1)
    # 'later event wins' when two assays fall on one input row
    last_on_row = np.r_[rr[1:] != rr[:-1], True]
    gaps_prev = np.r_[np.inf, np.diff(a.t.to_numpy())]
    gaps_next = np.r_[np.diff(a.t.to_numpy()), np.inf]
    for i, e in a.iterrows():
        val = float(e.value)
        x2 = bool(pd.isna(e.lo))   # no feasible time at the exact bounds: report the interval at 2u
        rows.append(dict(
            split=name, event_id=int(e.event_id), assay_time=e.timestamp,
            time_lo=e.t_lo_2u_ts if x2 else e.t_lo_ts, time_hi=e.t_hi_2u_ts if x2 else e.t_hi_ts,
            interval_width_min=e.width_min_2u if x2 else e.width_min,
            interval_components=e.n_components_2u if x2 else e.n_components, interval_at_2u=x2,
            kind=e.kind, input_row_time=frame["timestamp"].iloc[rr[i]],
            input_row_ambiguous=bool(e.x_row_ambiguous_any),
            gap_prev_h=gaps_prev[i], gap_next_h=gaps_next[i],
            close_pair=bool(min(gaps_prev[i], gaps_next[i]) < 2.0),
            value_on_lab_grid=bool(e.on_lab_grid_0p1 if name == "train" else e.on_lab_grid_0p01),
            time_near_whole_minute=bool(e.near_whole_minute),
            superseded_on_row=bool(not last_on_row[i]),
            suspect=bool(name == "val" and val > train_max),
            in_model_set=bool(in_model_row[rr[i]] and last_on_row[i]),
            value=val, value_lo=e.vmin_2u if x2 else e.vmin, value_hi=e.vmax_2u if x2 else e.vmax,
        ))
M = pd.DataFrame(rows)
M.to_csv(os.path.join(OUT, "manifest_full.csv"), index=False)
M.drop(columns=["value", "value_lo", "value_hi", "value_on_lab_grid"]).to_csv(
    os.path.join(OUT, "manifest_release.csv"), index=False)

# summary
summ = []
for name, g in M.groupby("split"):
    summ.append(dict(
        split=name, n_assays=len(g), in_model_set=int(g.in_model_set.sum()),
        straddle=int((g.kind == "straddle").sum()), on_grid=int((g.kind == "on_grid").sum()),
        # widths in minutes. Measured widths are inner bounds: bisection stops within 5 s of each edge,
        # and an edge at a neighbouring grid row sits 1e-6 h inside it (a full hour shows as 59.9999 min)
        width_le_5s=int((g.interval_width_min <= 5 / 60 + 1e-9).sum()),
        width_lt_30s=int((g.interval_width_min < 0.5).sum()),
        width_le_1min=int((g.interval_width_min <= 1 + 1e-9).sum()),
        width_gt_10min=int((g.interval_width_min > 10).sum()),
        width_ge_60min=int((g.interval_width_min >= 59.5).sum()),
        width_gt_120min=int((g.interval_width_min > 120 + 1e-6).sum()),
        width_max_min=float(g.interval_width_min.max()),
        width_missing=int(g.interval_width_min.isna().sum()),
        interval_at_2u=int(g.interval_at_2u.sum()), input_row_ambiguous=int(g.input_row_ambiguous.sum()),
        close_pair=int(g.close_pair.sum()), superseded_on_row=int(g.superseded_on_row.sum()),
        suspect=int(g.suspect.sum()),
        value_on_lab_grid=float(g.value_on_lab_grid.mean()),
        time_near_whole_minute=float(g.time_near_whole_minute.mean()),
        ambiguous_in_model=int((g.input_row_ambiguous & g.in_model_set).sum()),
    ))
S = pd.DataFrame(summ)
S.to_csv(os.path.join(OUT, "manifest_summary.csv"), index=False)
print(S.T.to_string())
