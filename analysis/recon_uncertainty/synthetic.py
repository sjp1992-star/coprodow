#!/usr/bin/env python3
"""Synthetic validation of the Dow assay reconstruction with known truth.

Truth schedules are interpolated onto the REAL hourly grids of the two Dow files (same
timestamps, gaps and campaign break), rounded to six significant figures (training file:
also stored as float32), recovered with the repository function, and compared with truth.

Scenarios
  S1  re-timed actual schedule : recovered values, times moved U(-30,+30) min, whole minutes
  S2  independent renewal      : gaps bootstrapped from the recovered gaps, whole-minute times,
                                 values = mean-reverting random walk on the lab grid
                                 (0.1 train / 0.01 val) with empirical increments (incl. repeats)
  S2s stress                   : as S2 with repeat probability forced to 0.30 (many flat runs)
  S3  close pairs              : S1 plus a re-read 1.0-2.0 h after 5 % of the assays

usage: synthetic.py [<outdir>] [--reps 20] [--cov-reps 3]
       (default outdir: results/repro/recon_uncertainty/synthetic; reads the Dow files; about 40 min)
synthetic_reps.csv holds value errors of the synthetic recoveries (dv_* columns, in the units of the
target): keep it local; public_tables.py writes the copy without them that is shipped in tables/.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402
import dow_events as de  # noqa: E402

MATCH_H = 1.5


def recovered_template(raw):
    tmpl = {}
    for name in ("train", "val"):
        r = raw[name]
        et = L.recover_with_pieces(r["t"], r["y"], r["float32"])
        v = et.df[et.df.kind_b == "vertex"]
        tt, vv = v.t.to_numpy(), v.value.to_numpy()
        g = np.diff(tt)
        g = g[g < 24.0]
        inc = np.diff(vv)[np.diff(tt) < 24.0]
        tmpl[name] = dict(T=tt, V=vv, gaps=g, inc=inc, vmax=float(vv[vv < 8.81].max()), vmean=float(np.mean(vv[vv < 8.81])))
    return tmpl


def quantise(v, res):
    return np.round(np.asarray(v) / res) * res


def make_truth(scn, name, tmpl, t_grid, rng):
    T0, V0 = tmpl[name]["T"], tmpl[name]["V"]
    res = 0.1 if name == "train" else 0.01
    span = (t_grid[0] - 6.0, t_grid[-1] + 6.0)
    if scn in ("S1", "S3"):
        keep = V0 < 8.81                      # leave the two suspects out of the truth
        Tb, V = T0[keep], V0[keep].copy()
        T = Tb.copy()
        for k in range(len(T)):               # move each assay by U(-30,+30) min, whole minutes,
            lo = T[k - 1] + 1.0 if k > 0 else -np.inf          # keeping >= 1 h to both neighbours
            hi = Tb[k + 1] - 1.0 if k + 1 < len(T) else np.inf
            for _ in range(20):
                c = np.round((Tb[k] + rng.uniform(-0.5, 0.5)) * 60) / 60
                if lo <= c <= hi:
                    T[k] = c
                    break
        if scn == "S3":
            pick = rng.random(len(T)) < 0.05
            Te = T[pick] + rng.uniform(1.0, 2.0, pick.sum())
            Te = np.round(Te * 60) / 60
            Ve = np.clip(quantise(V[pick] + rng.choice([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3], pick.sum()), res), 0, None)
            T = np.r_[T, Te]; V = np.r_[V, Ve]
            o = np.argsort(T, kind="stable"); T, V = T[o], V[o]
            ok = np.r_[True, np.diff(T) >= 1 / 6]
            T, V = T[ok], V[ok]
        return T, V
    # S2 / S2s : renewal + quantised mean-reverting random walk
    gaps, inc = tmpl[name]["gaps"], tmpl[name]["inc"]
    inc = inc[np.abs(inc) < 3.0]
    p0 = 0.30 if scn == "S2s" else None
    T = [span[0] + rng.uniform(0, 6)]
    while T[-1] < span[1]:
        T.append(T[-1] + rng.choice(gaps))
    T = np.round(np.asarray(T) * 60) / 60
    V = np.empty(len(T))
    V[0] = quantise(tmpl[name]["vmean"], res)
    mu, vmax = tmpl[name]["vmean"], tmpl[name]["vmax"]
    nz = inc[inc != 0]
    for k in range(1, len(T)):
        if p0 is not None:
            d = 0.0 if rng.random() < p0 else rng.choice(nz)
        else:
            d = rng.choice(inc)
        if d == 0.0:                       # a repeated lab value: exactly equal
            V[k] = V[k - 1]
            continue
        d -= 0.03 * (V[k - 1] - mu)
        V[k] = float(np.clip(quantise(V[k - 1] + d, res), 0.0, vmax))
    return T, V


def match(Tt, Tr):
    """One-to-one assignment minimising |dt| among pairs within MATCH_H hours."""
    big = 1e6
    C = np.abs(Tt[:, None] - Tr[None, :])
    C = np.where(C <= MATCH_H, C, big)
    ri, ci = linear_sum_assignment(C)
    ok = C[ri, ci] < big
    return ri[ok], ci[ok]


def classify_missed(Tt, Vt, missed_idx, u_abs=1e-4):
    lab = []
    for k in missed_idx:
        if k == 0 or k == len(Tt) - 1:
            lab.append("edge"); continue
        a, b = Vt[k - 1], Vt[k + 1]
        lin = a + (b - a) * (Tt[k] - Tt[k - 1]) / (Tt[k + 1] - Tt[k - 1])
        close = min(Tt[k] - Tt[k - 1], Tt[k + 1] - Tt[k]) < 2.0
        if Vt[k] == a == b:
            lab.append("flat_interior")
        elif abs(Vt[k] - lin) < u_abs:
            lab.append("collinear_slope")
        elif close:
            lab.append("close_pair")
        else:
            lab.append("other")
    return lab


def gap_stats(T):
    g = np.diff(T)
    g = g[g < 24.0]
    days = (T[-1] - T[0]) / 24.0
    return dict(n=len(T), per_day=len(T) / days if days > 0 else np.nan, gap_med=np.median(g),
                gap_p25=np.percentile(g, 25), gap_p75=np.percentile(g, 75), gap_mean=g.mean(),
                frac_lt2h=float(np.mean(g < 2.0)))


def one_rep(scn, name, raw, tmpl, rng, tol_mult=1.0, collapse=True, coverage=False):
    r = raw[name]
    tg, f32 = r["t"], r["float32"]
    Tt, Vt = make_truth(scn, name, tmpl, tg, rng)
    y = L.simulate_release(tg, Tt, Vt, f32)
    et = L.recover_with_pieces(tg, y, f32, tol_mult=tol_mult, collapse_straddle=collapse)
    ev = et.df[et.df.kind_b == "vertex"]
    Tr, Vr, Kr = ev.t.to_numpy(), ev.value.to_numpy(), ev.kind.to_numpy()
    # restrict truth to the observable span: inside runs, strictly between first and last grid row
    obs = np.zeros(len(Tt), bool)
    for lo, hi in de._contiguous_runs(tg, de.MAX_GAP_HOURS):
        obs |= (Tt > tg[lo] + 1e-9) & (Tt < tg[hi - 1] - 1e-9)
    Tt_o, Vt_o = Tt[obs], Vt[obs]
    ti, ri = match(Tt_o, Tr)
    dt = (Tr[ri] - Tt_o[ti]) * 60.0
    dv = Vr[ri] - Vt_o[ti]
    row_t = np.clip(np.searchsorted(tg, Tt_o[ti] + 1e-6, side="right") - 1, 0, len(tg) - 1)
    row_r = np.clip(np.searchsorted(tg, Tr[ri] + 1e-6, side="right") - 1, 0, len(tg) - 1)
    # observable flag: a recovered neighbour within 2 h
    gprev = np.r_[np.inf, np.diff(Tr)]
    gnext = np.r_[np.diff(Tr), np.inf]
    close_r = np.minimum(gprev, gnext) < 2.0
    iso = ~close_r[ri]
    missed = np.setdiff1d(np.arange(len(Tt_o)), ti)
    labs = classify_missed(Tt_o, Vt_o, missed)
    gt, gr = gap_stats(Tt_o), gap_stats(Tr)
    out = dict(scenario=scn, split=name, tol_mult=tol_mult, collapse=collapse,
               n_true=len(Tt_o), n_rec=len(Tr), n_match=len(ti),
               recall=len(ti) / len(Tt_o), precision=len(ri) / len(Tr),
               dt_med_min=float(np.median(np.abs(dt))), dt_p90_min=float(np.percentile(np.abs(dt), 90)),
               dt_p99_min=float(np.percentile(np.abs(dt), 99)), dt_max_min=float(np.max(np.abs(dt))),
               frac_dt_lt1min=float(np.mean(np.abs(dt) < 1.0)), frac_dt_lt10min=float(np.mean(np.abs(dt) < 10.0)),
               dv_med=float(np.median(np.abs(dv))), dv_p99=float(np.percentile(np.abs(dv), 99)),
               frac_dv_lt0005=float(np.mean(np.abs(dv) < 0.005)),
               x_row_agree=float(np.mean(row_t == row_r)),
               frac_close_flag=float(np.mean(close_r)),
               iso_dt_p99_min=float(np.percentile(np.abs(dt[iso]), 99)), iso_dt_max_min=float(np.max(np.abs(dt[iso]))),
               iso_frac_dt_lt1min=float(np.mean(np.abs(dt[iso]) < 1.0)), iso_dv_p99=float(np.percentile(np.abs(dv[iso]), 99)),
               iso_dv_max=float(np.max(np.abs(dv[iso]))), iso_x_row_agree=float(np.mean((row_t == row_r)[iso])),
               close_dt_med_min=float(np.median(np.abs(dt[~iso]))) if (~iso).any() else np.nan,
               close_dt_max_min=float(np.max(np.abs(dt[~iso]))) if (~iso).any() else np.nan,
               close_dv_max=float(np.max(np.abs(dv[~iso]))) if (~iso).any() else np.nan,
               missed_flat=labs.count("flat_interior"), missed_collinear=labs.count("collinear_slope"),
               missed_close=labs.count("close_pair"), missed_other=labs.count("other"),
               missed_edge=labs.count("edge"))
    for k, v in gt.items():
        out[f"true_{k}"] = v
    for k, v in gr.items():
        out[f"rec_{k}"] = v
    for kind in ("on_grid", "straddle"):
        m = Kr[ri] == kind
        out[f"dt_p90_{kind}"] = float(np.percentile(np.abs(dt[m]), 90)) if m.any() else np.nan
        out[f"n_{kind}"] = int(np.sum(Kr == kind))
    if coverage:
        u = L.point_tolerance(y, f32)
        cov, width, wide = [], [], []
        evv = ev.iloc[ri]
        for (e, ttrue) in zip(evv.itertuples(), Tt_o[ti]):
            q = L.event_interval(tg, y, u, int(e.a1), int(e.b2), float(e.t), coarse_min=5.0, fine_s=5.0, half_width_h=3.0)
            if q["n_components"] == 0:
                q = L.event_interval(tg, y, 2 * u, int(e.a1), int(e.b2), float(e.t), coarse_min=5.0, fine_s=5.0, half_width_h=3.0)
            lo, hi = q["lo"], q["hi"]
            j = Tr.searchsorted(e.t)
            if close_r[min(j, len(close_r) - 1)] or not np.isfinite(lo):   # widened rule for close pairs
                lo = np.nanmin([lo, e.t - 1.0]); hi = np.nanmax([hi, e.t + 1.0])
            cov.append(bool(np.isfinite(lo) and lo - 10 / 3600 <= ttrue <= hi + 10 / 3600))
            width.append((hi - lo) * 60 if np.isfinite(lo) else np.nan)
        out["interval_coverage"] = float(np.mean(cov))
        out["interval_width_med_min"] = float(np.nanmedian(width))
        out["interval_width_p95_min"] = float(np.nanpercentile(width, 95))
        # coverage among events whose time error exceeds 1 minute (the cases that matter)
        big = np.abs(dt) > 1.0
        out["coverage_when_dt_gt1min"] = float(np.mean(np.asarray(cov)[big])) if big.any() else np.nan
        out["n_dt_gt1min"] = int(big.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default=os.path.join(PKG, "results", "repro", "recon_uncertainty", "synthetic"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cov-reps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    raw = L.load_raw()
    tmpl = recovered_template(raw)
    rows = []
    t0 = time.time()
    for scn in ("S1", "S2", "S2s", "S3"):
        for name in ("train", "val"):
            for rep in range(a.reps):
                rng = np.random.default_rng(zlib.crc32(f"{scn}/{name}".encode()) + rep)
                rows.append({**one_rep(scn, name, raw, tmpl, rng, coverage=rep < a.cov_reps), "rep": rep})
            print(f"[{time.time()-t0:5.0f}s] {scn}/{name} done", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "synthetic_reps.csv"), index=False)
    # sensitivity on S1/S2: tolerance x2, x3; straddle collapse off
    for scn in ("S1", "S2"):
        for name in ("train", "val"):
            for tol, col in ((2.0, True), (3.0, True), (1.0, False)):
                for rep in range(5):
                    rng = np.random.default_rng(zlib.crc32(f"{scn}/{name}".encode()) + rep)
                    rows.append({**one_rep(scn, name, raw, tmpl, rng, tol_mult=tol, collapse=col), "rep": rep})
        print(f"[{time.time()-t0:5.0f}s] {scn} sensitivity done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "synthetic_reps.csv"), index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
