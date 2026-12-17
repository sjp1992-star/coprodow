"""Helpers: reconstruction bookkeeping, feasible intervals, joint value LP,
release simulation, and an event-list -> model-matrix loader that reproduces the
canonical Dow loader bit-for-bit when given the canonical events.

Never modifies the repository; imports its functions read-only.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# release: the repository's src/ unless SOFTSENSOR_SRC points elsewhere
SRC = os.environ.get("SOFTSENSOR_SRC",
                     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import dow_events as de  # noqa: E402
from dow_events import (point_tolerance, recover_assay_events,  # noqa: E402
                        _contiguous_runs, MAX_GAP_HOURS)

TARGET = "y:Impurity"


# ---------------------------------------------------------------------------
# raw data
# ---------------------------------------------------------------------------
def load_raw():
    """Raw frames exactly as data_loaders.load_dow_data reads them (before recovery)."""
    from data_loaders import DOW_DIR, _dow_hours
    tr = pd.read_csv(DOW_DIR / "ImpurityDataSet_Training_OutliersRemoved_fixed.csv")
    va = pd.read_csv(DOW_DIR / "ImpurityDataset_Validation.csv")
    out = {}
    for name, df in (("train", tr), ("val", va)):
        date_cols = [c for c in df.columns if "date" in c.lower() or "id" in c.lower() or "primary id" in c.lower()]
        if date_cols:
            df.rename(columns={date_cols[0]: "timestamp"}, inplace=True)
        for col in df.columns:
            if col not in ["timestamp"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        t = _dow_hours(df["timestamp"])
        out[name] = dict(df=df, t=t, y=df[TARGET].to_numpy(dtype=float), float32=(name == "train"),
                         t0=pd.to_datetime(df["timestamp"].iloc[0]))
    return out


# ---------------------------------------------------------------------------
# recovery with per-event piece bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class EventTable:
    df: pd.DataFrame          # one row per event (incl. boundary), time-sorted
    events: object            # the AssayEvents returned by the repository function


def recover_with_pieces(t, y, float32, tol_mult=1.0, collapse_straddle=True):
    """Call the repository recovery and attach, for every vertex event, the row
    range [a1, b2] spanned by its two flanking kept pieces (left piece start ..
    right piece end).  Boundary events get their single piece."""
    ev = recover_assay_events(t, y, float32=float32, tol_mult=tol_mult,
                              collapse_straddle=collapse_straddle)
    pieces = ev.pieces
    # split kept pieces into runs: consecutive pieces touch (gap 0 or 1 row) inside a run
    runs = []
    cur = [pieces[0]]
    for p, q in zip(pieces[:-1], pieces[1:]):
        if q[0] - p[1] <= 1 and t[q[0]] - t[p[1]] <= MAX_GAP_HOURS:
            cur.append(q)
        else:
            runs.append(cur)
            cur = [q]
    runs.append(cur)
    # isolated single-sample runs produce a boundary event without a piece
    recs = []
    for r_i, run in enumerate(runs):
        recs.append(dict(run=r_i, kind_b="start", a1=run[0][0], b2=run[0][1], t_lo_row=run[0][0]))
        for j in range(len(run) - 1):
            (a1, b1), (a2, b2) = run[j], run[j + 1]
            recs.append(dict(run=r_i, kind_b="vertex", a1=a1, b1=b1, a2=a2, b2=b2))
        recs.append(dict(run=r_i, kind_b="end", a1=run[-1][0], b2=run[-1][1]))
    ne = len(ev.t)
    if len(recs) != ne:
        raise AssertionError(f"event bookkeeping mismatch: {len(recs)} vs {ne}")
    df = pd.DataFrame(recs)
    df["t"] = ev.t
    df["value"] = ev.value
    df["kind"] = ev.kind
    df["row"] = ev.row
    # sanity: vertex events are non-boundary, start/end are boundary
    assert np.all((df.kind_b == "vertex") == (df.kind != "boundary"))
    return EventTable(df=df, events=ev)


# ---------------------------------------------------------------------------
# feasible interval of one vertex time (local two-piece model)
# ---------------------------------------------------------------------------
def _two_piece_lp(tt, yy, uu, s, want=None):
    """Feasibility (and optionally min/max of the vertex value c) of a continuous
    two-piece line with its vertex at time s through rows tt (all within tolerance uu).

    f(t) = c + mL (t - s) for t <= s,  c + mR (t - s) for t > s.
    Returns (feasible, cmin, cmax)."""
    from scipy.optimize import linprog
    d = tt - s
    left = d <= 0
    A = np.zeros((len(tt), 3))
    A[:, 0] = 1.0
    A[left, 1] = d[left]
    A[~left, 2] = d[~left]
    A_ub = np.vstack([A, -A])
    b_ub = np.concatenate([yy + uu, -(yy - uu)])
    bounds = [(None, None)] * 3
    if want is None:
        res = linprog(np.zeros(3), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        return res.status == 0, np.nan, np.nan
    lo = linprog(np.array([1.0, 0, 0]), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if lo.status == 2:
        return False, np.nan, np.nan
    hi = linprog(np.array([-1.0, 0, 0]), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    cmin = float(lo.x[0]) if lo.status == 0 else -np.inf
    cmax = float(hi.x[0]) if hi.status == 0 else np.inf
    return True, cmin, cmax


def event_interval(t, y, u, a1, b2, t_hat, coarse_min=5.0, fine_s=20.0, half_width_h=None):
    """Feasible set of the vertex time for one event, scanned on a coarse grid over
    (t[a1], t[b2]) and refined at every coarse boundary by bisection.

    Returns dict(lo, hi, n_components, feasible_at_hat, vmin, vmax) where [lo, hi]
    is the hull of the feasible set (hours) and vmin/vmax the range of the vertex value
    over it."""
    tt, yy, uu = t[a1:b2 + 1], y[a1:b2 + 1], u[a1:b2 + 1]
    lo_lim, hi_lim = t[a1] + 1e-6, t[b2] - 1e-6
    if half_width_h is not None:
        lo_lim = max(lo_lim, t_hat - half_width_h)
        hi_lim = min(hi_lim, t_hat + half_width_h)
    step = coarse_min / 60.0
    grid = np.arange(lo_lim, hi_lim + 1e-12, step)
    if len(grid) == 0 or abs(grid[-1] - hi_lim) > 1e-9:
        grid = np.append(grid, hi_lim)
    grid = np.unique(np.append(grid, np.clip(t_hat, lo_lim, hi_lim)))
    feas = np.array([_two_piece_lp(tt, yy, uu, s)[0] for s in grid])
    at_hat = bool(_two_piece_lp(tt, yy, uu, float(np.clip(t_hat, lo_lim, hi_lim)))[0])
    if not feas.any():
        return dict(lo=np.nan, hi=np.nan, n_components=0, feasible_at_hat=at_hat,
                    vmin=np.nan, vmax=np.nan, edge_lo=False, edge_hi=False)
    idx = np.flatnonzero(feas)
    comps = 1 + int(np.sum(np.diff(idx) > 1))

    def refine(a, b):  # a feasible, b infeasible
        while abs(b - a) > fine_s / 3600.0:
            m = 0.5 * (a + b)
            if _two_piece_lp(tt, yy, uu, m)[0]:
                a = m
            else:
                b = m
        return a
    i0, i1 = idx[0], idx[-1]
    lo = grid[i0] if i0 == 0 else refine(grid[i0], grid[i0 - 1])
    hi = grid[i1] if i1 == len(grid) - 1 else refine(grid[i1], grid[i1 + 1])
    vals = []
    for s in np.unique(np.concatenate([[lo, hi], grid[idx]])):
        ok, cmin, cmax = _two_piece_lp(tt, yy, uu, s, want="c")
        if ok:
            vals += [cmin, cmax]
    return dict(lo=float(lo), hi=float(hi), n_components=comps, feasible_at_hat=at_hat,
                vmin=float(np.min(vals)) if vals else np.nan, vmax=float(np.max(vals)) if vals else np.nan,
                edge_lo=bool(i0 == 0), edge_hi=bool(i1 == len(grid) - 1))


# ---------------------------------------------------------------------------
# joint LP: vertex values for given vertex times, exact consistency with release
# ---------------------------------------------------------------------------
def joint_values(t, y, u, T, V0=None, max_gap_hours=MAX_GAP_HOURS, refine=True, cap_extra=1.0, vmin=None):
    """Given vertex times T (sorted; must include each run's first and last grid time),
    find vertex values V minimising the Chebyshev slack s in
        |interp(t_i; T, V) - y_i| <= u_i (1 + s)   for every row i,
    so s <= 0 proves the piecewise-linear function with vertices (T, V) rounds back to
    every published value.  Ties broken toward V0 with a tiny L1 penalty.  vmin (e.g. 0.0)
    bounds every vertex value from below (assay values are concentrations, never negative).
    Returns (V, s)."""
    from scipy.optimize import linprog
    from scipy import sparse
    T = np.asarray(T, float)
    n, m = len(t), len(T)
    j = np.searchsorted(T, t, side="right") - 1
    j = np.clip(j, 0, m - 2)
    w = (t - T[j]) / (T[j + 1] - T[j])
    if np.any(w < -1e-9) or np.any(w > 1 + 1e-9):
        raise ValueError("a grid row lies outside the vertex span")
    rows = np.repeat(np.arange(n), 2)
    cols = np.stack([j, j + 1], 1).ravel()
    vals = np.stack([1 - w, w], 1).ravel()
    M = sparse.csr_matrix((vals, (rows, cols)), shape=(n, m))
    # variables: V (m), s (1), and p,q >= 0 for |V - V0| (2m) when V0 given
    use_pen = V0 is not None
    nv = m + 1 + (2 * m if use_pen else 0)
    # rows scaled by 1/u_i: |interp/u - y/u| <= 1 + s.  (Unscaled, the slack coefficient u_i
    # can fall below HiGHS's small-matrix-value threshold (1e-9) for zero readings, where
    # u = 5e-10; HiGHS then drops it and wrongly reports the LP infeasible.)
    Dg = sparse.diags(1.0 / u)
    Ms = (Dg @ M).tocsr()
    ones = sparse.csr_matrix(np.ones((n, 1)))
    blocks_hi = [Ms, -ones]
    blocks_lo = [-Ms, -ones]
    if use_pen:
        Z = sparse.csr_matrix((n, 2 * m))
        blocks_hi.append(Z); blocks_lo.append(Z)
    A_ub = sparse.vstack([sparse.hstack(blocks_hi), sparse.hstack(blocks_lo)]).tocsr()
    b_ub = np.concatenate([y / u + 1.0, -y / u + 1.0])
    c = np.zeros(nv); c[m] = 1.0
    vb = (None, None) if vmin is None else (float(vmin), None)
    bounds = [vb] * m + [(-1.0, None)]
    A_eq = b_eq = None
    if use_pen:
        c[m + 1:] = 1e-6
        bounds += [(0, None)] * (2 * m)
        I = sparse.identity(m, format="csr")
        A_eq = sparse.hstack([I, sparse.csr_matrix((m, 1)), -I, I]).tocsr()
        b_eq = np.asarray(V0, float)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return None, np.inf
    s_star = float(res.x[m])
    if not refine:
        return res.x[:m], s_star
    # stage 2: keep every row within u (1 + s* + cap_extra) and minimise the summed excess over
    # half a rounding quantum, so as many rows as possible round back exactly.
    # Exactness is judged against the 6-s.f. decimal value y6 with half a quantum (u_ex);
    # the stage-1 bound |interp - y| <= u (1 + s*) stays as a hard constraint.
    cap = max(s_star, 0.0) + cap_extra
    y6 = de._round_sigfigs(y)
    u_ex = np.maximum(0.5 * 0.999 * de.quantum(y6), 5e-10)
    Me = (sparse.diags(1.0 / u_ex) @ M).tocsr()
    I_n = sparse.identity(n, format="csr")
    Z_n = sparse.csr_matrix((n, n))
    A2 = sparse.vstack([sparse.hstack([Ms, Z_n]), sparse.hstack([-Ms, Z_n]),
                        sparse.hstack([Me, -I_n]), sparse.hstack([-Me, -I_n])]).tocsr()
    b2 = np.concatenate([y / u + 1.0 + cap, -y / u + 1.0 + cap, y6 / u_ex + 1.0, -y6 / u_ex + 1.0])
    c2 = np.r_[np.zeros(m), np.ones(n)]
    res2 = linprog(c2, A_ub=A2, b_ub=b2, bounds=[vb] * m + [(0.0, None)] * n, method="highs")
    if res2.status != 0:
        return res.x[:m], s_star
    # the returned slack is the stage-1 optimum s*: a property of the vertex times alone
    # (the smallest worst-row deviation any choice of values can achieve)
    return res2.x[:m], s_star


def roundtrip_exact(t, y, T, V, float32, max_gap_hours=MAX_GAP_HOURS):
    """Fraction of rows reproduced exactly (same 6-s.f. value) by the vertices (T, V)."""
    rec = np.interp(t, T, V)
    if float32:
        rec = np.float32(rec).astype(float)
    q = np.maximum(np.maximum(de.quantum(y), de.quantum(rec)), 1e-8)
    rr = de._round_sigfigs(rec)
    off = np.abs(rr - y) / q
    return float(np.mean(off < 0.5)), float(off.max())


# ---------------------------------------------------------------------------
# release simulation (for synthetic validation)
# ---------------------------------------------------------------------------
def simulate_release(t_grid, T_true, V_true, float32, max_gap_hours=MAX_GAP_HOURS):
    """Interpolate assays onto the hourly grid, round to 6 s.f. (+ float32 storage for
    the training file), exactly as the published column was produced.  Grid rows outside
    the assay span inside a run are filled by flat extrapolation (as np.interp does)."""
    out = np.empty(len(t_grid))
    for lo, hi in _contiguous_runs(t_grid, max_gap_hours):
        out[lo:hi] = np.interp(t_grid[lo:hi], T_true, V_true)
    out = de._round_sigfigs(out)
    if float32:
        out = np.float32(out).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# event list -> model matrices, mirroring data_loaders.load_dow_data + prepare_dow_features
# ---------------------------------------------------------------------------
def frames_from_events(raw, ev_train, ev_val, remove_y_spikes=True, spike_mode="drop"):
    """Build the two hourly-grid frames the canonical loader returns, from event lists.

    ev_* : DataFrame with columns t (hours on that file's clock), value, kind (anything
           but 'boundary' counts as an assay).  Row = last grid hour at or before t,
           as in dow_events (searchsorted(t+1e-6, 'right') - 1).
    Multiple events on one row: the later one wins, as in the canonical loader."""
    out = []
    for name, ev in (("train", ev_train), ("val", ev_val)):
        r = raw[name]
        df = r["df"].copy()
        t = r["t"]
        n = len(df)
        e = ev[ev["kind"] != "boundary"].sort_values("t", kind="stable")
        row = np.clip(np.searchsorted(t, e["t"].to_numpy() + 1e-6, side="right") - 1, 0, n - 1)
        y_new = np.full(n, np.nan)
        kind = np.full(n, "interpolated", dtype=object)
        t_new = np.full(n, np.nan)
        y_new[row] = e["value"].to_numpy()
        kind[row] = e["kind"].to_numpy()
        t_new[row] = e["t"].to_numpy()
        df[TARGET] = y_new
        df["_assay_time_h"] = t_new
        df["_assay_kind"] = kind
        out.append(df)
    train_df, val_df = out
    if remove_y_spikes:
        train_max = float(np.nanmax(train_df[TARGET].to_numpy(dtype=float)))
        spike = val_df[TARGET].to_numpy(dtype=float) > train_max
        val_df.loc[spike, TARGET] = np.nan
        val_df.loc[spike, "_assay_kind"] = "spike"
    return train_df, val_df


def matrices_from_frames(train_df, val_df):
    from data_loaders import prepare_dow_features, resolve_kiv_indices, DOW_KIVS
    X_train, X_val, y_train, y_val, feat_names, t_train, t_val = prepare_dow_features(
        train_df, val_df, n_lags=5, return_times=True)
    kiv_idx = resolve_kiv_indices(DOW_KIVS, feat_names)
    return {"X_train": np.asarray(X_train, float), "X_val": np.asarray(X_val, float),
            "y_train": np.asarray(y_train, float), "y_val": np.asarray(y_val, float),
            "t_train": np.asarray(t_train, float), "t_val": np.asarray(t_val, float),
            "feat_names": feat_names, "kiv_indices": kiv_idx}
