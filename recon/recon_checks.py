#!/usr/bin/env python3
"""Every number reported about the reconstruction itself, with its definition, in one file.

usage: recon_checks.py [<manifest_dir> [<intervals_raw.csv>]]
       (defaults: results/recon/manifest, results/recon/intervals/intervals_raw.csv)
       reads files that hold Dow assay values; what it writes holds none (times, counts, aggregates)
       reads manifest_full.csv; writes interval_anatomy.csv (one row per assay: interval width, close
       pair, single other grid row on one side, gap inside a piece, and how far one straight line
       through both flanking pieces misses the column at best (Chebyshev fit), in units of u) and
       recon_checks.csv
A  round trip with the recovered assay values: re-interpolate on the hourly grid (float32 for the
   training file), round to 6 s.f., compare with the released column.  exact = |diff| < 0.5 unit.
B  joint re-fit at the recovered times, per run.  Chebyshev fit (stage 1 of t4lib.joint_values): the
   worst row sits at (1 + s*) u, u = rounding tolerance (half a unit in the 6th s.f., plus the float32
   storage error in the training file); also reported in units of the 6th s.f.  Stage-2 values (the
   ones make_alternatives.py uses: worst row allowed up to (2 + s*) u, as many rows as possible
   within half a unit) re-rounded: share of rows exact (= rows_exact in alternatives_meta.csv).
C  internal evidence for the between-hour (straddle) assays: value on the laboratory reporting grid
   (0.1 training, 0.01 validation, |v - grid| < 1e-3), time within 6 s of a whole minute or of a
   quarter hour (raw recovered time).
D  feasible intervals (manifest; the 12 / 38 assays with no feasible time at the exact bounds use
   the interval at doubled bounds), and the anatomy of the intervals of an hour or more.
E  validation gaps of at most one hour, other than the four gaps that touch the two suspects.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # release: recon/
import t4lib as L  # noqa: E402
import dow_events as de  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "recon", "manifest")
IV = (sys.argv[2] if len(sys.argv) > 2
      else os.path.join(REPO, "results", "recon", "intervals", "intervals_raw.csv"))
raw = L.load_raw()
M = pd.read_csv(os.path.join(MD, "manifest_full.csv"))


def line_miss(tt, yy, uu):
    """Best single straight line through rows tt (Chebyshev fit, rows scaled by 1/u):
    smallest possible worst-row |line - y| / u.  <= 1 means one line reproduces every row."""
    tau, w = tt - tt.mean(), 1.0 / uu
    one = np.ones_like(tt)
    res = linprog([0, 0, 1], A_ub=np.r_[np.c_[w, tau * w, -one], np.c_[-w, -tau * w, -one]],
                  b_ub=np.r_[yy * w, -yy * w], bounds=[(None, None), (None, None), (0, None)], method="highs")
    assert res.status == 0, res.message
    a, b, _ = res.x
    return float(np.max(np.abs(a + b * tau - yy) / uu))

A = pd.read_csv(IV)

# interval anatomy
an = []
for name in ("train", "val"):
    r = raw[name]
    t, y = r["t"], r["y"]
    u = L.point_tolerance(y, r["float32"])
    a = A[(A.split == name) & (A.kind_b == "vertex")].sort_values("t").reset_index(drop=True)
    m = M[M.split == name].reset_index(drop=True)
    assert len(a) == len(m) and (a.event_id.to_numpy() == m.event_id.to_numpy()).all()
    for i, e in a.iterrows():
        a1, b1, a2, b2 = int(e.a1), int(e.b1), int(e.a2), int(e.b2)
        nl, nr = b1 - a1 + 1, b2 - a2 + 1
        tt, yy, uu = t[a1:b2 + 1], y[a1:b2 + 1], u[a1:b2 + 1]
        an.append(dict(split=name, event_id=int(e.event_id), time=m.assay_time[i], kind=m.kind[i],
                       width=m.interval_width_min[i], at2u=bool(m.interval_at_2u[i]), close=bool(m.close_pair[i]),
                       one_row=bool(nl <= 2 or nr <= 2),
                       gap_in_piece=bool(max(t[b1] - t[a1] - (nl - 1), t[b2] - t[a2] - (nr - 1)) > 0.5),
                       line_dev_over_u=line_miss(tt, yy, uu)))
AN = pd.DataFrame(an)
AN.to_csv(os.path.join(MD, "interval_anatomy.csv"), index=False)
rows = []


def add(block, split, metric, value, definition):
    rows.append(dict(block=block, split=split, metric=metric, value=value, definition=definition))


for name in ("train", "val"):
    r = raw[name]
    t, y, f32 = r["t"], r["y"], r["float32"]
    u = L.point_tolerance(y, f32)
    et = L.recover_with_pieces(t, y, f32)
    df = et.df
    T, V = df.t.to_numpy(), df.value.to_numpy()
    # A: round trip with the recovered values
    rec = np.interp(t, T, V)
    if f32:
        rec = np.float32(rec).astype(float)
    q = np.maximum(np.maximum(de.quantum(y), de.quantum(rec)), 1e-8)
    off = np.abs(de._round_sigfigs(rec) - y) / q
    add("A", name, "rows", len(y), "released rows")
    add("A", name, "frac_rows_exact", float(np.mean(off < 0.5)), "recovered values, re-interpolated and re-rounded")
    add("A", name, "max_dev_units", float(off.max()), "largest |re-rounded - released| in units of the 6th s.f.")
    # B: joint re-fit per run
    worst_s, worst_dev, worst_u, ex_rows, n_rows = -np.inf, 0.0, 0.0, 0.0, 0
    for lo, hi in L._contiguous_runs(t, L.MAX_GAP_HOURS):
        sel = (T >= t[lo] - 1e-9) & (T <= t[hi - 1] + 1e-9)
        if sel.sum() < 2:
            continue
        TT, VV = T[sel], V[sel]
        o = np.argsort(TT, kind="stable")
        TT, VV = TT[o], VV[o]
        keep = np.r_[True, np.diff(TT) > 1e-9]
        TT, VV = TT[keep], VV[keep]
        Vj, s = L.joint_values(t[lo:hi], y[lo:hi], u[lo:hi], TT, V0=VV)
        V1, s1 = L.joint_values(t[lo:hi], y[lo:hi], u[lo:hi], TT, refine=False)
        worst_s = max(worst_s, s1)
        if Vj is None or V1 is None:
            continue
        pre = np.interp(t[lo:hi], TT, V1)
        qq = np.maximum(de.quantum(y[lo:hi]), 1e-8)
        worst_dev = max(worst_dev, float(np.max(np.abs(pre - y[lo:hi]) / qq)))
        worst_u = max(worst_u, float(np.max(np.abs(pre - y[lo:hi]) / u[lo:hi])))
        e, _ = L.roundtrip_exact(t[lo:hi], y[lo:hi], TT, Vj, f32)
        ex_rows += e * (hi - lo)
        n_rows += hi - lo
    add("B", name, "s_star", float(worst_s), "run-level Chebyshev slack s* (worst row at (1 + s*) u), worst run")
    add("B", name, "chebyshev_max_dev_tolerances", worst_u, "Chebyshev fit, largest |interp - y| / u before rounding; exact needs <= 1")
    add("B", name, "chebyshev_max_dev_units", worst_dev, "same, in units of the 6th s.f.")
    add("B", name, "stage2_frac_rows_exact", ex_rows / n_rows,
        "stage-2 values re-rounded: share of rows exact (= rows_exact in alternatives_meta.csv)")
    # C: internal evidence for straddles (raw recovered times)
    st = df[(df.kind_b == "vertex") & (df.kind == "straddle")]
    vv, mins = st.value.to_numpy(), st.t.to_numpy() * 60
    grid = 0.1 if name == "train" else 0.01
    add("C", name, "straddle_assays", len(st), "between-hour assays (collapsed straddle pairs)")
    add("C", name, "frac_on_lab_grid", float(np.mean(np.abs(vv - np.round(vv / grid) * grid) < 1e-3)),
        f"value within 1e-3 of the {grid} reporting grid; chance {2e-3 / grid:.0%}")
    add("C", name, "frac_within_6s_of_minute", float(np.mean(np.abs(mins - np.round(mins)) < 0.1)),
        "time within 6 s of a whole minute; chance 20%")
    add("C", name, "frac_within_6s_of_quarter_hour", float(np.mean(np.abs(mins / 15 - np.round(mins / 15)) * 15 < 0.1)),
        "time within 6 s of a quarter hour; chance 1.3%")
    # D: intervals
    g = M[M.split == name]
    w = g.interval_width_min
    add("D", name, "assays", len(g), "recovered assays")
    add("D", name, "width_le_5s", int((w <= 5 / 60 + 1e-9).sum()), "measured width (an inner bound) of the feasible interval at most 5 s (bisection resolution)")
    add("D", name, "width_lt_30s", int((w < 0.5).sum()), "feasible interval narrower than 30 s")
    add("D", name, "width_le_1min", int((w <= 1 + 1e-9).sum()), "feasible interval at most 1 min wide")
    add("D", name, "width_ge_1h", int((w >= 59.5).sum()),
        "feasible interval of an hour or more (>= 59.5 min; an edge at a neighbouring grid row sits 1e-6 h inside it, "
        f"so a full hour shows as 59.9999 min; nearest widths either side: {w[w < 59.5].max():.4f} and "
        f"{w[w >= 59.5].min():.4f})")
    add("D", name, "width_gt_2h", int((w > 120 + 1e-6).sum()),
        "feasible interval longer than two hours (measured width > 120 min; measured widths are inner bounds)")
    add("D", name, "width_max_min", float(w.max()), "widest feasible interval (min)")
    add("D", name, "interval_at_2u", int(g.interval_at_2u.sum()), "the scan finds no feasible time at the exact bounds; interval at 2u")
    an = AN[AN.split == name]
    add("D", name, "line_dev_median_all", float(an.line_dev_over_u.median()),
        "best single straight line through both pieces (Chebyshev): worst-row miss in u; median over all assays")
    add("D", name, "single_line_fits", int((an.line_dev_over_u <= 1 + 1e-6).sum()),
        "assays whose two pieces one straight line reproduces within u (rounding-tie artefacts): "
        + "; ".join(an[an.line_dev_over_u <= 1 + 1e-6].time.astype(str)))
    a = an[an.width >= 59.5]
    nc = a[~a.close & ~a.one_row]
    add("D", name, "ge_1h_close_or_one_row", int((a.close | a.one_row).sum()),
        "of the >= 1 h intervals: neighbour < 2 h away, or a single other grid row on one side")
    ncc = nc[nc.line_dev_over_u > 1 + 1e-6]
    add("D", name, "ge_1h_nearly_collinear", len(nc),
        f"of the >= 1 h intervals: neither; {len(ncc)} weak corners (single line misses by "
        f"{ncc.line_dev_over_u.min() if len(ncc) else np.nan:.2f}-{ncc.line_dev_over_u.max() if len(ncc) else np.nan:.2f} u), "
        f"{len(nc) - len(ncc)} rounding-tie artefacts (one line fits)")
    b = an[(an.width > 1 + 1e-9) & (an.width < 59.5)]
    add("D", name, "1min_to_1h", len(b),
        f"intervals wider than 1 min and shorter than 1 h; close or one-row: {int((b.close | b.one_row).sum())}; "
        f"single line misses by {b.line_dev_over_u.min():.2f}-{b.line_dev_over_u.max():.1f} u")
    c = an[an.width <= 5 / 60 + 1e-9]
    add("D", name, "le_5s_line_dev_min", float(c.line_dev_over_u.min()),
        f"intervals of at most 5 s: smallest single-line miss in u (median {c.line_dev_over_u.median():.0f} u)")

# E: validation gaps of at most one hour (re-read pattern), suspects excluded
v = M[M.split == "val"].copy()
v["tt"] = pd.to_datetime(v.assay_time)
v = v.sort_values("tt").reset_index(drop=True)
gap = np.diff(v.tt.values).astype("timedelta64[s]").astype(float) / 3600
adj = set()
for i in np.flatnonzero(v.suspect.values):
    adj |= {i - 1, i}
keep = np.array([k not in adj for k in range(len(gap))])
add("E", "val", "gaps_other", int(keep.sum()), "validation gaps other than the four that touch a suspect")
add("E", "val", "gaps_le_1h", int(np.sum(gap[keep] <= 1 + 1e-6)), "of these, at most 1 h")
add("E", "val", "frac_gaps_le_1h", float(np.mean(gap[keep] <= 1 + 1e-6)), "share at most 1 h")
add("E", "val", "gaps_le_1h03", int(np.sum(gap[keep] <= 1.05)), "of these, at most 1 h 3 min (two are 1 h 2 s and 1 h 24 s)")
R = pd.DataFrame(rows)
R.to_csv(os.path.join(MD, "recon_checks.csv"), index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 70)
print(R[["block", "split", "metric", "value"]].to_string(index=False))
