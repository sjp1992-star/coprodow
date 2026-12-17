"""Event-based laboratory-feedback simulation.

A laboratory sample j is drawn at time s_j, its result is known to the plant only
from its arrival time a_j = s_j + d_j, and some results never arrive (lost).
Predictions are made at times tau_i.  A result is usable for the prediction at
tau_i iff it is not lost, a_j <= tau_i and s_j < tau_i (a sample never informs
its own prediction).  Every residual is the BASE residual at the sampling time,
e_j = y_j - yhat_base(s_j), read from the stored base prediction (Algorithm 1).

Time units: FCC = 10-min steps, Dow = hours.  Nothing here sees the target except
through e_j / y_j at returned samples, and through scoring in the caller.

Correction variants (all share alpha, the initial state r0 and the output limit B
of the released corrector):

  arrival      Algorithm 1 as written: every new result, in order of arrival
               (ties by sampling time), updates  D <- a e_j + (1-a) D.
  sampled      the state is the same EMA run over all returned results sorted by
               SAMPLING time (re-filtered whenever a result arrives out of order).
  newest       the released code path generalised (sparse_lab.returned_source_index
               + RecursiveResidualCorrector.apply_scheduled): the state is updated
               only when the newest returned SAMPLE changes, with that sample only.
  closedloop   classical closed-loop bias update (the form analysed by Shardt and
               Huang and by Griesing-Scheiwe et al. 2020):
               D <- D + K (y_j - yhat_final(s_j)) = D + K (e_j - D_applied(s_j)),
               i.e. the innovation uses the correction that was applied at the
               sampling time.  Identical to `arrival` when every result returns
               before any later result has been processed.

arrival / sampled / newest coincide whenever results become usable one at a time
and in sampling order (a constant delay on a per-step grid, or the published
whole-interval Dow delays).  They differ under random delays (out-of-order
arrival) and when several results become usable between two predictions (e.g. a
clock-time delay on the irregular Dow assay grid).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

VARIANTS = ("arrival", "sampled", "newest", "closedloop")


@dataclass
class Feedback:
    """Deployment feedback of one cell under one timing condition."""
    s: np.ndarray        # sample times, ascending (float)
    e: np.ndarray        # base residuals at the sample times
    y: np.ndarray        # laboratory values at the sample times
    a: np.ndarray        # arrival times (float); np.inf = never arrives
    pred_index: np.ndarray  # index of s_j in pred_times (int), for closed-loop


def arrival_order(fb: Feedback) -> np.ndarray:
    """Indices of the returned results in arrival order (ties: sampling time)."""
    ok = np.isfinite(fb.a)
    idx = np.flatnonzero(ok)
    order = np.lexsort((fb.s[idx], fb.a[idx]))
    return idx[order]


def _schedule(pred_times: np.ndarray, fb: Feedback):
    """For each prediction time, the list of results that become usable at it.

    Returns an int array `start` of length n+1 and the arrival-ordered event index
    array `ev`, such that ev[start[i]:start[i+1]] become usable at pred_times[i].
    A result with a_j <= tau but s_j >= tau (only possible at zero delay, s_j = tau)
    is deferred to the next prediction time.
    """
    ev = arrival_order(fb)
    n = len(pred_times)
    # usable time of each event: first tau with a_j <= tau and s_j < tau
    a = fb.a[ev]
    s = fb.s[ev]
    i_a = np.searchsorted(pred_times, a, side="left")          # first tau >= a_j
    i_s = np.searchsorted(pred_times, s, side="right")         # first tau  > s_j
    use_at = np.maximum(i_a, i_s)
    # stable re-sort by usable index (keeps arrival order within one index)
    o = np.argsort(use_at, kind="stable")
    ev, use_at = ev[o], use_at[o]
    keep = use_at < n
    ev, use_at = ev[keep], use_at[keep]
    start = np.searchsorted(use_at, np.arange(n + 1), side="left")
    return ev, start


def newest_sequence(pred_times, fb: Feedback):
    """The released rule as an event list.

    Returns (idx, tau): the samples that become the newest usable result, in the order in which
    they do, and the first prediction time at which each one is the newest.  Folding exactly these
    results, each at its tau, in that order reproduces the released rule (one update with the newest
    returned sample whenever it changes): intermediate results that are overtaken before the next
    prediction, and late results older than the newest one, are never folded.
    """
    pred_times = np.asarray(pred_times, dtype=float)
    ev, start = _schedule(pred_times, fb)
    best_s, best_j, last = -np.inf, -1, -1
    idx, tau = [], []
    for i in range(len(pred_times)):
        for j in ev[start[i]:start[i + 1]]:
            if fb.s[j] > best_s:
                best_s, best_j = fb.s[j], j
        if best_j >= 0 and best_j != last:
            idx.append(best_j)
            tau.append(pred_times[i])
            last = best_j
    return np.asarray(idx, dtype=int), np.asarray(tau, dtype=float)


def run_correction(pred_times, fb: Feedback, variant: str, alpha: float, r0: float,
                   clip: Optional[float], gain: Optional[float] = None,
                   return_state: bool = False) -> Dict[str, np.ndarray]:
    """Correction applied at every prediction time, and the persistence forecast.

    Returns dict with
      adj        correction added to the base prediction at each tau_i (after clip)
      newest_s   sampling time of the newest usable sample at tau_i (nan if none)
      newest_y   laboratory value of that sample (persistence forecast; nan if none)
      n_usable   number of usable results at tau_i
    """
    if variant not in VARIANTS:
        raise ValueError(variant)
    pred_times = np.asarray(pred_times, dtype=float)
    n = len(pred_times)
    ev, start = _schedule(pred_times, fb)
    alpha = float(alpha)
    K = alpha if gain is None else float(gain)

    adj = np.empty(n)
    newest_s = np.full(n, np.nan)
    newest_y = np.full(n, np.nan)
    n_usable = np.zeros(n, dtype=int)

    state = float(r0)
    cnt = 0
    best_s = -np.inf
    best_j = -1
    last_src = -1
    # sampled-order re-filter bookkeeping
    s_sorted = []          # sampling times of usable results, ascending
    e_sorted = []
    st_sorted = []         # EMA state after each element
    # closed-loop needs the applied correction at each sampling time
    applied = np.full(n, np.nan) if variant == "closedloop" else None

    for i in range(n):
        new = ev[start[i]:start[i + 1]]
        if len(new):
            cnt += len(new)
            for j in new:
                if fb.s[j] > best_s:
                    best_s, best_j = fb.s[j], j
            if variant == "arrival":
                for j in new:
                    state = alpha * fb.e[j] + (1.0 - alpha) * state
            elif variant == "newest":
                if best_j != last_src:
                    state = alpha * fb.e[best_j] + (1.0 - alpha) * state
                    last_src = best_j
            elif variant == "sampled":
                lo = len(s_sorted)
                for j in new:
                    k = bisect.bisect_right(s_sorted, fb.s[j])
                    s_sorted.insert(k, fb.s[j])
                    e_sorted.insert(k, fb.e[j])
                    st_sorted.insert(k, np.nan)
                    lo = min(lo, k)
                prev = r0 if lo == 0 else st_sorted[lo - 1]
                for k in range(lo, len(s_sorted)):
                    prev = alpha * e_sorted[k] + (1.0 - alpha) * prev
                    st_sorted[k] = prev
                state = st_sorted[-1]
            elif variant == "closedloop":
                for j in new:
                    d_at_s = applied[fb.pred_index[j]]
                    state = state + K * (fb.e[j] - d_at_s)
        out = state
        if clip is not None:
            out = float(np.clip(out, -clip, clip))
        adj[i] = out
        if applied is not None:
            applied[i] = out
        if best_j >= 0:
            newest_s[i] = best_s
            newest_y[i] = fb.y[best_j]
        n_usable[i] = cnt
    res = {"adj": adj, "newest_s": newest_s, "newest_y": newest_y, "n_usable": n_usable}
    return res


def persistence_from(newest_y: np.ndarray, prior: float) -> np.ndarray:
    out = np.array(newest_y, dtype=float)
    out[~np.isfinite(out)] = float(prior)
    return out


def out_of_order_fraction(fb: Feedback) -> float:
    """Share of returned results that arrive after a later-sampled result."""
    ok = np.isfinite(fb.a)
    a = fb.a[ok]
    if len(a) < 2:
        return 0.0
    # results are indexed in sampling order; j is overtaken if some k > j has a_k < a_j
    suffix_min = np.minimum.accumulate(a[::-1])[::-1]
    overtaken = np.zeros(len(a), dtype=bool)
    overtaken[:-1] = suffix_min[1:] < a[:-1]
    return float(overtaken.mean())


# ---------------------------------------------------------------------------
# timing models
# ---------------------------------------------------------------------------
def make_arrivals(s: np.ndarray, kind: str, *, unit_per_hour: float, rng=None,
                  hours: float = 0.0, median_h: float = 0.0, sigma: float = 0.0,
                  count: int = 1, sample_times_all: Optional[np.ndarray] = None,
                  loss: float = 0.0) -> np.ndarray:
    """Arrival times of the samples s (same units as s).

    kind:
      fixed      a = s + hours                       (clock-time turnaround)
      lognormal  a = s + median_h * exp(sigma Z)      (random turnaround)
      count      a = time of the sample `count` positions later in
                 `sample_times_all` (the published Dow protocol: D whole assay
                 intervals); inf when that sample does not exist
    loss: probability that a result never arrives (independent of everything).
    """
    s = np.asarray(s, dtype=float)
    if kind == "fixed":
        a = s + hours * unit_per_hour
    elif kind == "lognormal":
        z = rng.standard_normal(len(s))
        a = s + median_h * np.exp(sigma * z) * unit_per_hour
    elif kind == "count":
        allt = np.asarray(sample_times_all, dtype=float)
        pos = np.searchsorted(allt, s) + int(count)
        a = np.full(len(s), np.inf)
        ok = pos < len(allt)
        a[ok] = allt[pos[ok]]
    else:
        raise ValueError(kind)
    if loss > 0:
        lost = rng.uniform(size=len(s)) < loss
        a = a.copy()
        a[lost] = np.inf
    return a


# ---------------------------------------------------------------------------
# Griesing-Scheiwe, Shardt, Perez-Zuniga and Yang (2020), J. Process Control 92,
# 310-318: bias update for variable time delay and variable sampling time.
# ---------------------------------------------------------------------------
def gs2020_bounds(sample_times: np.ndarray, kind: str = "minmax", break_gap: float = np.inf):
    """Bounds [N_lo, N_hi] on the sampling interval, in grid steps, from a schedule
    known before deployment (the training samples).  `break_gap`: intervals at least
    this long are plant shutdowns, not sampling intervals, and are ignored.
      minmax   the hard bounds the theorem needs (floor of min, ceil of max interval)
      q05_95   5th and 95th percentiles (a practical choice the theorem does not cover)
    """
    g = np.diff(np.sort(np.asarray(sample_times, float)))
    g = g[(g > 0) & (g < break_gap)]
    if kind == "minmax":
        lo, hi = float(g.min()), float(g.max())
    elif kind == "q05_95":
        lo, hi = (float(v) for v in np.percentile(g, [5, 95]))
    else:
        raise ValueError(kind)
    n_lo = max(1, int(np.floor(lo)))
    n_hi = max(n_lo, int(np.ceil(hi)))
    return n_lo, n_hi


def run_gs2020(pred_times, fb: Feedback, n_lo: int, n_hi: int, r0: float,
               clip: Optional[float]) -> Dict[str, np.ndarray]:
    """The bias update term of Griesing-Scheiwe et al. (2020), Eq. (17), run on the
    unit grid of the process (Dow: hours; FCC: 10-min steps):

        G_B(z) = -1 / (N_hi - N_lo + 1 - sum_{i=N_lo}^{N_hi} z^-i)

    driven, as in their Fig. 2, by the zero-order-held error of the CORRECTED
    estimate at the newest returned sample, eps_j = yhat(s_j) - y_j:

        (N_hi - N_lo + 1) b_h = sum_{i=N_lo}^{N_hi} b_{h-i} - w_h,
        w_h = eps of the newest sample with a_j <= h and s_j < h (0 before the first).

    The prediction at time tau uses b at grid point floor(tau).  b starts at r0
    (history before the stream = r0), the output limit is applied to the
    correction as for every other variant.  Their stability theorem (Thm 3.2)
    needs d_max < N_lo; outside it the recursion is run unchanged.
    """
    pred_times = np.asarray(pred_times, dtype=float)
    n_lo, n_hi = int(n_lo), int(n_hi)
    M = float(n_hi - n_lo + 1)
    ok = np.isfinite(fb.a)
    g0 = int(np.floor(min(pred_times.min(), fb.s.min())))
    g1 = int(np.floor(pred_times.max()))
    G = g1 - g0 + 1
    # first grid point at which each returned sample is usable: h >= a_j and h > s_j
    use = np.full(len(fb.s), np.iinfo(np.int64).max, dtype=np.int64)
    use[ok] = np.maximum(np.ceil(fb.a[ok]), np.floor(fb.s[ok]) + 1).astype(np.int64) - g0
    gs_idx = np.floor(fb.s).astype(np.int64) - g0          # grid point in force at s_j
    order = np.argsort(use, kind="stable")
    use_sorted = use[order]
    # state with n_hi steps of history (= r0) in front
    pad = n_hi
    b = np.empty(pad + G)
    b[:pad] = r0
    csum = np.zeros(pad + G + 1)                           # csum[k] = sum(b[:k])
    csum[1:pad + 1] = np.cumsum(b[:pad])
    held_s, w = -np.inf, 0.0
    p = 0
    lim = clip if clip is not None else np.inf
    for h in range(G):
        while p < len(use_sorted) and use_sorted[p] <= h:
            j = order[p]
            if fb.s[j] > held_s:
                held_s = fb.s[j]
                bj = b[pad + gs_idx[j]] if gs_idx[j] >= -pad else r0
                w = float(np.clip(bj, -lim, lim)) - fb.e[j]   # eps = yhat(s_j) - y_j
            p += 1
        k = pad + h
        win = csum[k - n_lo + 1] - csum[k - n_hi]           # sum_{i=n_lo}^{n_hi} b[k-i]
        b[k] = (win - w) / M
        csum[k + 1] = csum[k] + b[k]
    gi = np.floor(pred_times).astype(np.int64) - g0
    adj = b[pad + gi]
    if clip is not None:
        adj = np.clip(adj, -clip, clip)
    return {"adj": adj}
