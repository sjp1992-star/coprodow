#!/usr/bin/env python3
"""Generate alternative valid reconstructions of the Dow assay schedule (Table tab:supp_alternatives).

Every alternative is consistent with the released column under the stated
interpolation-and-rounding model; the joint Chebyshev slack s of each split is recorded
(s <= 0: every published row reproduced; canonical s is about 0.4-0.5, i.e. within one
rounding quantum, see README).

Random family (20 replicates, seeds 1..20), applied to train and val independently:
  (a) timing: one Gibbs-type sweep over the vertices whose feasible interval is wider than
      30 s; a time drawn U(lo, hi) is accepted only if the local joint LP (neighbouring
      vertices, values free but non-negative) stays as consistent as before; no two assays
      closer than 1 h (the canonical minimum: an hourly release cannot separate two assays in
      one hour) and no assay inside a gap of the release (rows missing, so the release says
      nothing there and an assay moved into it gets an extrapolated, unidentified value);
      all values then re-solved by the run-level joint LP, and any run that ends up less
      consistent than the canonical one has its moves reverted (last first);
  (b) hidden assays in flat pieces: a flat piece of duration D carries
      k = max(0, round(D / g) - 1) undetectable assays, g drawn from the recovered gaps of
      that split, placed evenly (+/- 0.25 g jitter, whole minutes, >= 1 h from any event,
      never inside a gap of the release),
      value = the flat value (exactly consistent with the release);
  (c) hidden assays on sloped pieces: each sloped piece longer than 1.5 x the median gap
      receives one undetectable assay with probability p_s ~ U(0, P_S_MAX) per replicate,
      at a uniform interior time, value on the piece's line.
Bounding cases:
  tol2, tol3        recovery with the feasibility tolerance x2 / x3
  split_all         every straddle kept as two on-the-hour assays (collapse off):
                    consistent with the release, contradicted by the lab-grid evidence
  hidden_dense      (b) with g = 10th-percentile gap in every flat piece + (c) with p_s = 1
  timing_lo/hi      every movable vertex pushed (in time order) to the lowest / highest time
                    that keeps the schedule consistent
usage: make_alternatives.py [<outdir>] [--reps 20] [--intervals <intervals_raw.csv>]
       (defaults: results/repro/recon_uncertainty/alternatives, results/recon/intervals/intervals_raw.csv
        as written by recon/intervals.py; reads the Dow files; about 50 min)
Writes one <name>.pkl per schedule and alternatives_meta.csv.  Both hold Dow assay values (the schedules,
and the value range and value changes in the *_vmin, *_vmax, *_dv_* columns): keep them local;
public_tables.py writes the copy of alternatives_meta.csv without those columns that is shipped in tables/.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402

P_S_MAX = 0.10
MIN_SPACING_H = 1.0     # the canonical minimum spacing; an hourly release cannot separate closer assays
VMIN = None             # no hard bound inside the LPs: zero readings carry u = 5e-10, and a hard V >= 0
                        # turns 1e-9-sized round-off on them into large spurious slack
EPS_NEG = 0.005         # a move is rejected if it needs a vertex value below -0.005 (half the finest lab grid)


def in_release_gap(t, x):
    """True where x lies strictly inside a gap of the release (consecutive rows > 1 h apart)."""
    x = np.atleast_1d(np.asarray(x, float))
    i = np.searchsorted(t, x, side="right")
    ok = (i > 0) & (i < len(t))
    out = np.zeros(len(x), bool)
    ii = i[ok]
    out[ok] = (t[ii] - t[ii - 1] > 1.0 + 1e-6) & (x[ok] > t[ii - 1] + 1e-6) & (x[ok] < t[ii] - 1e-6)
    return out


def base_tables(raw, A):
    """Canonical event table per split joined with its feasible intervals."""
    out = {}
    for name in ("train", "val"):
        r = raw[name]
        et = L.recover_with_pieces(r["t"], r["y"], r["float32"])
        df = et.df.copy()
        a = A[A.split == name].set_index("event_id")
        df = df.join(a[["lo", "hi", "vmin", "vmax", "n_components"]], how="left")
        out[name] = dict(df=df, pieces=et.events.pieces)
    return out


def _window_check(t, y, u, T, k, w=3):
    """Joint Chebyshev slack of the vertices T[k-w .. k+w] (values free) over the rows they span,
    and the value this local LP gives vertex k: a local relaxation of the run-level joint LP used
    to accept or reject a move of vertex k."""
    a, b = max(0, k - w), min(len(T) - 1, k + w)
    i0 = int(np.searchsorted(t, T[a] - 1e-9, side="left"))
    i1 = int(np.searchsorted(t, T[b] + 1e-9, side="right"))
    if i1 - i0 < 2:
        return -1.0, np.nan
    V, s = L.joint_values(t[i0:i1], y[i0:i1], u[i0:i1], T[a:b + 1], refine=False, vmin=VMIN)
    return s, (np.nan if V is None else float(V[k - a]))


def _window_slack(t, y, u, T, k, w=3):
    return _window_check(t, y, u, T, k, w)[0]


def timing_draw_seq(raw, bt, name, rng, mode="random", tries=12):
    """One Gibbs-type sweep over the vertices whose feasible time interval is wider than 30 s.
    A proposed time (uniform in the event's feasible interval, or its lowest / highest feasible
    time for the bounding modes) is accepted only if the local joint LP over the neighbouring
    vertices (their values free, times as currently drawn) is no less consistent with the
    release than before the move, so the drawn schedule stays jointly consistent; values are
    then re-solved by the run-level joint LP (see joint_slack)."""
    r = raw[name]
    t, y = r["t"], r["y"]
    u = L.point_tolerance(y, r["float32"])
    df = bt[name]["df"].copy().sort_values("t", kind="stable").reset_index(drop=True)
    T = df.t.to_numpy().copy()
    kb = df.kind_b.to_numpy()
    lo_a, hi_a = df.lo.to_numpy(), df.hi.to_numpy()
    n_moved, n_tried = 0, 0
    moves = []
    run_limit = {}
    for lo_r, hi_r in L._contiguous_runs(t, L.MAX_GAP_HOURS):
        idx = np.flatnonzero((T >= t[lo_r] - 1e-9) & (T <= t[hi_r - 1] + 1e-9))
        if len(idx) >= 2:
            _, s0 = L.joint_values(t[lo_r:hi_r], y[lo_r:hi_r], u[lo_r:hi_r], T[idx], refine=False, vmin=VMIN)
            run_limit[(lo_r, hi_r)] = max(s0, 0.0) + 1e-6
        if len(idx) < 3:
            continue
        for p in range(1, len(idx) - 1):
            i = idx[p]
            if kb[i] != "vertex" or not np.isfinite(lo_a[i]) or hi_a[i] - lo_a[i] < 0.5 / 60:
                continue
            n_tried += 1
            Tr = T[idx]
            lo = max(lo_a[i], Tr[p - 1] + MIN_SPACING_H)
            hi = min(hi_a[i], Tr[p + 1] - MIN_SPACING_H)
            if hi <= lo:
                continue
            base = _window_slack(t, y, u, Tr, p)
            if not np.isfinite(base):
                continue
            thr = max(base, 0.0) + 1e-6
            run_thr = run_limit[(lo_r, hi_r)]

            def ok(sv):
                if in_release_gap(t, sv)[0]:                   # no assay inside a gap of the release
                    return False
                T2 = Tr.copy(); T2[p] = sv
                s_w, v_p = _window_check(t, y, u, T2, p)
                if s_w > thr or not (v_p >= -EPS_NEG):         # cheap local pre-filter (+ no negative value)
                    return False
                _, s_run = L.joint_values(t[lo_r:hi_r], y[lo_r:hi_r], u[lo_r:hi_r], T2, refine=False, vmin=VMIN)
                return s_run <= run_thr                      # the run stays as consistent as canonical
            new = None
            if mode == "random":
                for _ in range(tries):
                    sv = float(rng.uniform(lo, hi))
                    if ok(sv):
                        new = sv
                        break
            else:
                # bisection toward the requested end of the feasible set around the current time
                inner, outer = Tr[p], (lo if mode == "lo" else hi)
                if ok(outer):
                    new = outer
                else:
                    for _ in range(14):
                        mid = 0.5 * (inner + outer)
                        if ok(mid):
                            inner = mid
                        else:
                            outer = mid
                    new = inner
            if new is not None and abs(new - T[i]) > 1.0 / 3600:
                moves.append((i, T[i], new))
                T[i] = new
                n_moved += 1
    df["t"] = T
    return df, dict(n_tried=int(n_tried), n_moved=int(n_moved)), moves


def _run_solve(t, y, u, T, V0, lo, hi):
    """Values (stage-2 LP, tie-broken toward V0) and the run's slack s*.  s* is taken from the
    plain stage-1 LP (no tie-break penalty), the same quantity the sampler's acceptance uses."""
    sel = np.flatnonzero((T >= t[lo] - 1e-9) & (T <= t[hi - 1] + 1e-9))
    if len(sel) < 2:
        return sel, None, -np.inf
    V, _ = L.joint_values(t[lo:hi], y[lo:hi], u[lo:hi], T[sel], V0=V0[sel], vmin=VMIN)
    _, s = L.joint_values(t[lo:hi], y[lo:hi], u[lo:hi], T[sel], refine=False, vmin=VMIN)
    return sel, V, s


def solve_values(raw, name, df, canon_slack=None, moves=None):
    """Re-solve every vertex value with the run-level joint LP (values consistent with the
    drawn times).  If a run is less consistent than the canonical run (slack above the canonical
    slack + 1e-3, or a solver failure), the timing moves inside that run are reverted, last
    first, until it is not.  Returns (df, worst slack, rows-exact share, n_reverted)."""
    r = raw[name]
    t, y = r["t"], r["y"]
    u = L.point_tolerance(y, r["float32"])
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    T, V0 = df.t.to_numpy().copy(), df.value.to_numpy().copy()
    if np.any(np.diff(T) <= 1e-9):
        raise ValueError("duplicate event times")
    worst, exact_rows, n_rows, n_rev = -np.inf, 0.0, 0, 0
    for ri, (lo, hi) in enumerate(L._contiguous_runs(t, L.MAX_GAP_HOURS)):
        sel, V, sr = _run_solve(t, y, u, T, V0, lo, hi)
        if V is None and len(sel) < 2:
            continue
        lim = (canon_slack[ri] + 1e-3) if canon_slack is not None else np.inf
        if (V is None or sr > lim) and moves:
            run_moves = [mv for mv in moves if t[lo] - 1e-9 <= mv[2] <= t[hi - 1] + 1e-9]
            # moves are logged by row index of the pre-sort table; map by time instead
            for (_, old, new) in reversed(run_moves):
                k = int(np.argmin(np.abs(T - new)))
                T[k] = old
                n_rev += 1
                o = np.argsort(T, kind="stable"); T, V0 = T[o], V0[o]
                df = df.iloc[o].reset_index(drop=True)
                sel, V, sr = _run_solve(t, y, u, T, V0, lo, hi)
                if V is not None and sr <= lim:
                    break
        if V is None:
            raise RuntimeError(f"{name} run {ri}: joint LP failed even after reverting")
        # a moved vertex that ends up with a negative value is put back (the release would then
        # need a negative concentration), and the run is re-solved
        if moves:
            for _ in range(20):
                Ts, bad = T[sel], []
                for (_, old, new) in moves:
                    k = np.flatnonzero(np.abs(Ts - new) < 1e-9)
                    if len(k) and V[k[0]] < -EPS_NEG:
                        bad.append((old, new))
                if not bad:
                    break
                for old, new in bad:
                    kk = int(np.argmin(np.abs(T - new)))
                    T[kk] = old
                    n_rev += 1
                o = np.argsort(T, kind="stable"); T, V0 = T[o], V0[o]
                df = df.iloc[o].reset_index(drop=True)
                moves = [mv for mv in moves if (mv[1], mv[2]) not in bad]
                sel, V, sr = _run_solve(t, y, u, T, V0, lo, hi)
                if V is None:
                    raise RuntimeError(f"{name} run {ri}: joint LP failed after the sign repair")
        V0[sel] = V
        worst = max(worst, sr)
        ex, _ = L.roundtrip_exact(t[lo:hi], y[lo:hi], T[sel], V, r["float32"])
        exact_rows += ex * (hi - lo)
        n_rows += hi - lo
    df["t"], df["value"] = T, V0
    return df, worst, exact_rows / max(n_rows, 1), n_rev


def canonical_run_slacks(raw, name, df):
    r = raw[name]
    t, y = r["t"], r["y"]
    u = L.point_tolerance(y, r["float32"])
    T, V0 = df.sort_values("t").t.to_numpy(), df.sort_values("t").value.to_numpy()
    out = []
    for lo, hi in L._contiguous_runs(t, L.MAX_GAP_HOURS):
        _, V, sr = _run_solve(t, y, u, T, V0, lo, hi)
        out.append(sr)
    return out


def flat_and_sloped_pieces(raw, name, pieces):
    r = raw[name]
    t, y = r["t"], r["y"]
    flat, sloped = [], []
    for (a, b) in pieces:
        if b - a < 1:
            continue
        (flat if np.ptp(y[a:b + 1]) == 0 else sloped).append((a, b))
    return flat, sloped


def add_hidden(raw, bt, name, df, rng, g_mode="random", p_s=0.0):
    """Insert undetectable assays into flat pieces (+ sloped pieces with prob p_s)."""
    r = raw[name]
    t, y = r["t"], r["y"]
    ev = df[df.kind != "boundary"]
    gaps = np.diff(ev.t.to_numpy())
    gaps = gaps[gaps < 24]
    g25, g10, gmed = np.percentile(gaps, 25), np.percentile(gaps, 10), np.median(gaps)
    flat, sloped = flat_and_sloped_pieces(raw, name, bt[name]["pieces"])
    existing = np.sort(df.t.to_numpy())
    add_t, add_v, add_k = [], [], []

    def free(c):
        allt = np.r_[existing, add_t]
        return np.all(np.abs(allt - c) >= 1.0) and not in_release_gap(t, c)[0]
    for (a, b) in flat:
        T0, T1 = t[a], t[b]
        Dh = T1 - T0
        g = g25 if g_mode == "p25" else (g10 if g_mode == "p10" else float(rng.choice(gaps)))
        k = int(max(0, round(Dh / g) - 1))
        for j in range(1, k + 1):
            c = T0 + j * Dh / (k + 1) + (rng.uniform(-0.25, 0.25) * g if g_mode == "random" else 0.0)
            c = np.round(c * 60) / 60
            if T0 + 1.0 <= c <= T1 - 1.0 and free(c):
                add_t.append(c); add_v.append(float(y[a])); add_k.append("hidden_flat")
    for (a, b) in sloped:
        T0, T1 = t[a], t[b]
        if T1 - T0 < 1.5 * gmed + 2.0 or rng.random() >= p_s:
            continue
        c = np.round(rng.uniform(T0 + 1.0, T1 - 1.0) * 60) / 60
        if not free(c):
            continue
        m, q = L.de._lsq_line(t[a:b + 1], y[a:b + 1])
        add_t.append(c); add_v.append(float(m * c + q)); add_k.append("hidden_slope")
    if add_t:
        extra = pd.DataFrame(dict(t=add_t, value=add_v, kind=add_k))
        df = pd.concat([df[["t", "value", "kind"]], extra], ignore_index=True).sort_values("t", kind="stable")
    return df[["t", "value", "kind"]].reset_index(drop=True), len(add_t)


def joint_slack(raw, name, df):
    """Max over runs of the joint Chebyshev slack for the event list (vertices incl. boundaries)."""
    r = raw[name]
    t, y = r["t"], r["y"]
    u = L.point_tolerance(y, r["float32"])
    T = df.t.to_numpy()
    V0 = df.value.to_numpy()
    worst, exact_rows, n_rows = -np.inf, 0, 0
    for lo, hi in L._contiguous_runs(t, L.MAX_GAP_HOURS):
        sel = (T >= t[lo] - 1e-9) & (T <= t[hi - 1] + 1e-9)
        if sel.sum() < 2:
            continue
        TT, VV = T[sel], V0[sel]
        o = np.argsort(TT, kind="stable")
        TT, VV = TT[o], VV[o]
        keep = np.r_[True, np.diff(TT) > 1e-9]
        TT, VV = TT[keep], VV[keep]
        V, s = L.joint_values(t[lo:hi], y[lo:hi], u[lo:hi], TT, V0=VV, vmin=VMIN)
        worst = max(worst, s)
        if V is not None:
            ex, _ = L.roundtrip_exact(t[lo:hi], y[lo:hi], TT, V, r["float32"])
            exact_rows += ex * (hi - lo)
        n_rows += hi - lo
    return worst, exact_rows / n_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default=os.path.join(PKG, "results", "repro", "recon_uncertainty", "alternatives"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--intervals", default=os.path.join(PKG, "results", "recon", "intervals", "intervals_raw.csv"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    raw = L.load_raw()
    A = pd.read_csv(a.intervals)
    bt = base_tables(raw, A)
    meta_rows = []
    canon_ref = {}

    def save(rec):
        with open(os.path.join(a.outdir, f"{rec['name']}.pkl"), "wb") as f:
            pickle.dump(rec, f)
        m = dict(name=rec["name"], **rec["meta"])
        for name in ("train", "val"):
            d = rec[name]
            ev = d[d.kind != "boundary"].sort_values("t")
            g = np.diff(ev.t.to_numpy()); g = g[g < 24]
            days = (raw[name]["t"][-1] - raw[name]["t"][0]) / 24.0
            m[f"{name}_n"] = len(ev)
            m[f"{name}_per_day"] = len(ev) / days
            m[f"{name}_gap_med"] = float(np.median(g))
            m[f"{name}_gap_p25"] = float(np.percentile(g, 25))
            m[f"{name}_gap_p75"] = float(np.percentile(g, 75))
            m[f"{name}_frac_lt2h"] = float(np.mean(g < 2))
            s, ex = joint_slack(raw, name, d)
            m[f"{name}_joint_slack"] = s
            m[f"{name}_rows_exact"] = ex
            # plausibility diagnostics: value range, assays inside release gaps, and the largest
            # value change of a recovered (non-hidden) assay against its canonical counterpart
            m[f"{name}_vmin"] = float(ev.value.min())
            m[f"{name}_vmax"] = float(ev.value.max())
            m[f"{name}_n_in_gap"] = int(in_release_gap(raw[name]["t"], ev.t.to_numpy()).sum())
            c = canon_ref[name]
            evr = ev[~ev.kind.astype(str).str.startswith("hidden")]
            tc, vc = c.t.to_numpy(), c.value.to_numpy()
            j = np.clip(np.searchsorted(tc, evr.t.to_numpy()), 1, len(tc) - 1)
            j = np.where(np.abs(tc[j - 1] - evr.t.to_numpy()) < np.abs(tc[j] - evr.t.to_numpy()), j - 1, j)
            dv = np.abs(evr.value.to_numpy() - vc[j])
            m[f"{name}_dv_p99"] = float(np.percentile(dv, 99))
            m[f"{name}_dv_max"] = float(dv.max())
        meta_rows.append(m)
        pd.DataFrame(meta_rows).to_csv(os.path.join(a.outdir, "alternatives_meta.csv"), index=False)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)

    canon = {n: bt[n]["df"][["t", "value", "kind"]].copy() for n in ("train", "val")}
    canon_ref.update({n: canon[n][canon[n].kind != "boundary"].sort_values("t") for n in ("train", "val")})
    save(dict(name="canonical", train=canon["train"], val=canon["val"], meta=dict(family="canonical")))
    # random family
    cs = {n: canonical_run_slacks(raw, n, bt[n]["df"]) for n in ("train", "val")}
    print("canonical run slacks", cs, flush=True)

    def timed(name, rng, mode, meta):
        d, info, moves = timing_draw_seq(raw, bt, name, rng, mode)
        d, s1, ex1, nrev = solve_values(raw, name, d[["t", "value", "kind"]], cs[name], moves)
        meta[f"{name}_n_moved"] = info["n_moved"] - nrev
        meta[f"{name}_n_reverted"] = nrev
        return d

    for rep in range(1, a.reps + 1):
        rng = np.random.default_rng(20261128 + rep)
        p_s = float(rng.uniform(0, P_S_MAX))
        rec = dict(name=f"alt{rep:02d}", meta=dict(family="random", p_s=p_s))
        for name in ("train", "val"):
            d = timed(name, rng, "random", rec["meta"])
            d, n_add = add_hidden(raw, bt, name, d, rng, g_mode="random", p_s=p_s)
            d, _, _, _ = solve_values(raw, name, d)
            rec[name] = d[["t", "value", "kind"]]
            rec["meta"][f"{name}_n_hidden"] = n_add
        save(rec)
    # bounding cases
    for tol in (2.0, 3.0):
        rec = dict(name=f"tol{int(tol)}", meta=dict(family="bound", tol_mult=tol))
        for name in ("train", "val"):
            r = raw[name]
            et = L.recover_with_pieces(r["t"], r["y"], r["float32"], tol_mult=tol)
            rec[name] = et.df[["t", "value", "kind"]].copy()
        save(rec)
    rec = dict(name="split_all", meta=dict(family="bound"))
    for name in ("train", "val"):
        r = raw[name]
        et = L.recover_with_pieces(r["t"], r["y"], r["float32"], collapse_straddle=False)
        rec[name] = et.df[["t", "value", "kind"]].copy()
    save(rec)
    rng = np.random.default_rng(7)
    rec = dict(name="hidden_dense", meta=dict(family="bound", p_s=1.0))
    for name in ("train", "val"):
        d, n_add = add_hidden(raw, bt, name, canon[name].copy(), rng, g_mode="p10", p_s=1.0)
        rec[name] = d
        rec["meta"][f"{name}_n_hidden"] = n_add
    save(rec)
    for mode in ("lo", "hi"):
        rec = dict(name=f"timing_{mode}", meta=dict(family="bound"))
        for name in ("train", "val"):
            rec[name] = timed(name, None, mode, rec["meta"])[["t", "value", "kind"]]
        save(rec)
    print("done", flush=True)


if __name__ == "__main__":
    main()
