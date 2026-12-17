"""Recovery of the real laboratory assay events behind the Dow benchmark's
hourly ``y:Impurity`` column.

BACKGROUND (bug found 2026-07-10)
---------------------------------
The released Dow impurity column is NOT a series of laboratory measurements on
an hourly grid.  Qin et al. (2021, p.14) state it plainly: *"The Dow datasets
have hourly impurity data that were linearly interpolated to match the sampling
rate of the process data."*  The published column is therefore a
piecewise-linear interpolation of irregular assays, evaluated on the hourly
reporting grid and written out with **six significant figures** (the training
file additionally passed through float32 storage).

The old detector in ``data_loaders.py`` flagged an interpolated point when the
second difference of ``y`` was ``< 1e-10``.  A *rounded* straight line has a
second difference on the order of the rounding quantum -- ``1e-5`` for
``y in [1, 10)``, ``1e-4`` for ``y in [10, 100)`` -- so the test only caught the
points whose rounding errors happened to cancel.  Roughly 61% of the surviving
"real" points were interpolation artefacts one hour apart on a straight line,
which made a persistence baseline look near-perfect and pinned the adaptive EMA
gain at the top of its grid.

THE FIX: invert the generative process instead of thresholding a derivative
-------------------------------------------------------------------------
Generative model, in TIME (not row index):

    assays (t*_k, A_k), irregular
      -> y(t) continuous piecewise linear, vertices exactly at the assays
      -> sampled on the hourly grid
      -> formatted to 6 significant figures  (+ float32 storage, training file)

Inverse problem: *recover the vertex set of a continuous piecewise-linear
function from its rounded samples*.

1. Formatting error is bounded, per point, by

       u_i = q_i / 2 + slack_i,     q_i = 10 ** (floor(log10|y_i|) - 5)

   with ``slack_i`` the float32 spacing for the training file, 0 otherwise.
   ``q_i`` is *value dependent* -- that is precisely why a single absolute
   threshold cannot work, and why an earlier 2e-5 -> 1e-4 threshold sensitivity
   was an artefact: it straddles the quantum jump at ``y = 10``.

2. If grid points ``a..b`` lie on one true line, the chord through the
   *published* endpoints deviates from the published interior points by at most

       |y_i - chord(t_i)|  <=  u_i + max(u_a, u_b)                     (exact)

   That is the collinearity test.  It has no free parameter; ``tol_mult`` only
   buys headroom above the exact bound, and the recovered event set is verified
   to sit on a plateau in it.

3. Maximal collinear runs ("pieces") are grown greedily, so every piece is
   inextensible: a vertex necessarily exists at each piece boundary.  Two
   consecutive pieces meet at a vertex = a real assay.

     * pieces share a grid row  -> the assay landed on the hour;
     * pieces are one grid interval apart -> the assay landed strictly between
       two hours, leaving one kink point on each side (a "straddle pair").  The
       assay is recovered by intersecting the two flanking lines.

   Straddle pairs are the common case: a lab sample is not taken on the hour.
   Any pointwise detector must keep both flanking rows, double-counting one
   assay and handing the correction layer a one-hour-fresh, near-duplicate
   feedback value.  That is the residual form of the original bug.

   The 2-point piece joining a straddle pair carries no interior evidence and is
   dropped as a chord across the vertex -- but only when both its neighbours are
   genuine (>= 3-row) pieces.  Two adjacent assays less than two hours apart
   therefore stay separate, flagged ``ambiguous``.

4. CERTIFICATE.  For every retained piece we solve a 3-variable Chebyshev LP:
   does a line exist whose 6-significant-figure rounding reproduces *every*
   published value in that piece?  Since the retained pieces cover every row,
   ``s <= 0`` on all of them proves that the published column IS a rounded
   piecewise-linear function with vertices at the recovered assay times.
   Greedy maximality supplies the converse (no vertex is superfluous), so the
   recovered set is both sufficient and minimal.

   The certificate is not vacuous: ``s`` is driven positive by deleting a single
   true assay.  It is, however, monotone in the number of vertices -- adding
   spurious vertices can only help feasibility -- so sufficiency is proved by
   the LP and minimality by the segmentation, not the other way round.

The recovery is an offline data-preparation step.  The quantity it returns,
``A_k``, is the assay value itself; reading later rows to fix the slope of the
segment *after* the assay puts no future information into ``A_k``, any more than
Qin et al.'s removal of interpolated rows does.

Public API
----------
    quantum, format_slack, point_tolerance, assert_quantization
    recover_assay_events   -> AssayEvents          (certificate in ``.stats``)
    reconstruct_from_events, verify_roundtrip, tolerance_plateau
    legacy_interp_mask     (the buggy 2026-07-09 detector, for tests only)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

SIGFIGS = 6
#: grid runs are cut where the time gap exceeds this many hours; a single linear
#: interpolation segment is not credible across a multi-day production break.
MAX_GAP_HOURS = 24.0
#: smallest quantum we will ever assume (guards y == 0 and denormal values)
MIN_QUANTUM = 1e-9
#: multiplier on the exact formatting bound.  1.0 IS the bound; the parameter
#: exists only so the sensitivity of the recovered event set can be reported.
DEFAULT_TOL_MULT = 1.0


# ---------------------------------------------------------------------------
# 1. Quantisation model
# ---------------------------------------------------------------------------
def quantum(y: np.ndarray, sigfigs: int = SIGFIGS) -> np.ndarray:
    """Rounding quantum of a value written with `sigfigs` significant figures."""
    a = np.abs(np.asarray(y, dtype=float))
    safe = np.where(a > 0.0, a, 1.0)
    q = 10.0 ** (np.floor(np.log10(safe)) - (sigfigs - 1))
    return np.maximum(np.where(a > 0.0, q, MIN_QUANTUM), MIN_QUANTUM)


def format_slack(y: np.ndarray, float32: bool = False) -> np.ndarray:
    """Extra representation error on top of decimal formatting.

    The training file was stored as float32 before being written back out, so
    each value carries up to one float32 ulp of additional error.
    """
    y = np.asarray(y, dtype=float)
    if not float32:
        return np.zeros_like(y)
    return np.spacing(np.abs(y).astype(np.float32)).astype(float)


def point_tolerance(y: np.ndarray, float32: bool = False) -> np.ndarray:
    """u_i: maximum possible distance between the published and the true value."""
    return 0.5 * quantum(y) + format_slack(y, float32)


def assert_quantization(y: np.ndarray, float32: bool = False, name: str = "y") -> Dict[str, float]:
    """Fail loudly if the published values do not sit on the assumed grid.

    This guard makes the recovery falsifiable: if a future release of the data
    uses a different number of significant figures, or is not rounded at all,
    the loader refuses to run rather than silently mis-detecting interpolation.
    """
    y = np.asarray(y, dtype=float)
    yy = y[np.isfinite(y)]
    q = quantum(yy)
    dev = np.abs(yy - np.round(yy / q) * q)
    tol = 1e-12 * np.maximum(np.abs(yy), 1.0)
    if float32:
        tol = tol + 2.0 * format_slack(yy, True)
    bad = dev > tol
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{name}: values are not on the assumed {SIGFIGS}-significant-figure grid "
            f"(float32={float32}); {int(bad.sum())}/{len(yy)} violate it, first at "
            f"index {i}: y={yy[i]!r} q={q[i]:.3g} dev={dev[i]:.3g} tol={tol[i]:.3g}"
        )
    return {"n": float(len(yy)), "max_dev_over_tol": float(np.max(dev / np.maximum(tol, 1e-300)))}


# ---------------------------------------------------------------------------
# 2. Piecewise-linear segmentation on the TIME axis
# ---------------------------------------------------------------------------
def _contiguous_runs(t: np.ndarray, max_gap: float) -> List[Tuple[int, int]]:
    """[start, stop) index ranges separated by time gaps larger than `max_gap`."""
    cuts = np.flatnonzero(np.diff(t) > max_gap) + 1
    edges = np.concatenate([[0], cuts, [len(t)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 1]


def _chord_ok(t, y, u, a: int, b: int, mult: float) -> bool:
    """Necessary condition for collinearity: cheap, used to skip the LP.

    If a line exists that lands within ``u_i`` of every published point, then the
    chord through the published endpoints deviates from the published interior
    points by at most ``u_i + max(u_a, u_b)``.  Failing this test therefore
    proves no such line exists.
    """
    if b - a < 2:
        return True
    span = t[b] - t[a]
    if span <= 0:
        return False
    w = (t[a + 1:b] - t[a]) / span
    chord = y[a] + (y[b] - y[a]) * w
    return bool(np.all(np.abs(y[a + 1:b] - chord) <= mult * (u[a + 1:b] + max(u[a], u[b]))))


def _line_feasible(t, y, u, a: int, b: int, mult: float) -> bool:
    """EXACT test: does a line exist that rounds back to every published point a..b?

    This is the collinearity criterion.  It is parameter-free: ``mult`` scales
    the formatting bound and is 1.0 (the exact bound) by default; it exists only
    so the sensitivity of the recovered event set can be reported.
    """
    if b - a < 2:
        return True
    if not _chord_ok(t, y, u, a, b, mult):
        return False
    return _chebyshev_line(t[a:b + 1], y[a:b + 1], mult * u[a:b + 1])[2] <= 1e-9


def _segment_run(t, y, u, lo: int, hi: int, mult: float) -> List[Tuple[int, int]]:
    """Maximal (inextensible) collinear pieces over the inclusive range [lo, hi].

    Greedy left-to-right extension.  Every piece is certified (a line exists
    that reproduces its published values) and inextensible (adding the next grid
    point destroys that property), so a vertex necessarily sits at each boundary.
    """
    pieces: List[Tuple[int, int]] = []
    i = lo
    while i < hi:
        j = i + 1
        while j + 1 <= hi and _line_feasible(t, y, u, i, j + 1, mult):
            j += 1
        pieces.append((i, j))
        i = j
    return pieces


def _lsq_line(t: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Least-squares line -- the well-conditioned estimator used for vertices.

    The Chebyshev line certifies a piece; it is a poor point estimate because any
    line inside the feasible polytope scores the same.  Intersecting two
    Chebyshev lines is ill-conditioned when the slopes are close.  Least squares
    is unbiased under the (near-uniform) rounding error and is what the assay
    times and values are estimated from.
    """
    if len(t) == 2:
        m = (y[1] - y[0]) / (t[1] - t[0])
        return float(m), float(y[0] - m * t[0])
    tm = t.mean()
    m = float(np.dot(t - tm, y - y.mean()) / np.dot(t - tm, t - tm))
    return m, float(y.mean() - m * tm)


def _straddle_position(lineL, lineR, t1, t2, y1, y2, u1, u2) -> Optional[float]:
    """Where in [t1, t2] does the vertex sit?  ``None`` = this is not a straddle.

    If a single vertex sits at fraction ``w`` of the interval, then ``t1`` lies on
    the left line and ``t2`` on the right one, so

        m_chord = w * mL + (1 - w) * mR

    -- the chord slope is a *convex combination* of the two line slopes.  Solving
    gives ``w``, and ``w in [0, 1]`` is exactly the condition that the lines cross
    inside the interval.  A chord whose slope falls outside the two line slopes
    (the apex of a spike, say: +2.6/h, then -30/h, then -0.03/h) is not a chord
    across one vertex -- it is a real, steep segment whose endpoints are both
    assays.

    Solving for ``w`` instead of intersecting the lines directly keeps the
    ill-conditioned case explicit: when the kink is smaller than the slope noise,
    the vertex cannot be located within the hour, and mid-interval is as good as
    anywhere -- but only if the two lines then *coincide*.  Two parallel lines
    that are offset describe a discontinuity, not a straddle, and must not be
    collapsed.  That is what the final guard catches.

    In the non-degenerate branch the guard is an identity, not a test: ``w`` is
    defined so that the lines meet at ``t*``.  The discriminating evidence for a
    straddle is therefore ``w in [0, 1]`` alone, plus the requirement in
    ``_drop_straddle_chords`` that at least one neighbour be long enough to have
    been *verified* as a line.
    """
    (mL, cL), (mR, cR) = lineL, lineR
    dt = t2 - t1
    slope_tol = 3.0 * (u1 + u2) / dt
    meet_tol = 4.0 * (u1 + u2)
    if abs(mL - mR) <= slope_tol:
        w = 0.5
    else:
        w = (y2 - y1) / dt                                    # chord slope
        w = (w - mR) / (mL - mR)
        if not (-0.05 <= w <= 1.05):
            return None
        w = float(np.clip(w, 0.0, 1.0))
    ts = t1 + w * dt
    if abs((mL * ts + cL) - (mR * ts + cR)) > meet_tol:       # lines do not meet there
        return None
    return w


def _drop_straddle_chords(pieces, lines, t, y, u) -> List[bool]:
    """Drop each 2-row chord that is geometrically consistent with one interior vertex.

    Two dropped chords may not be adjacent: they share a grid row, and removing
    both would leave a two-hour hole between the surviving pieces.  Scanning left
    to right and skipping a chord whose predecessor was dropped keeps every
    surviving piece separated from its neighbour by at most one grid interval.

    At least one neighbour must span three or more rows.  A two-point line is
    exactly determined but *unverified*: nothing in the data distinguishes one
    off-grid vertex from two on-the-hour vertices when neither side carries
    interior evidence, and collapsing on that little evidence merges the noise of
    an ordinary process signal into fictitious segments (a random walk drops from
    ~1.0 pieces per row to 0.76).  Requiring three rows on *both* sides is too
    strict in the other direction: two assays about two hours apart leave only two
    grid points on the line between them, and refusing to collapse either
    flanking chord turns those two assays into four on-the-hour ones an hour
    apart -- the original bug in miniature.  One verified side is the line between.
    """
    keep = [True] * len(pieces)
    for j in range(1, len(pieces) - 1):
        a, b = pieces[j]
        if b - a != 1 or not keep[j - 1]:
            continue
        pa, pb = pieces[j - 1], pieces[j + 1]
        if max(pa[1] - pa[0], pb[1] - pb[0]) < 2:
            continue                                   # neither side is a verified line
        if _straddle_position(lines[j - 1], lines[j + 1], t[a], t[b],
                              y[a], y[b], u[a], u[b]) is not None:
            keep[j] = False
    return keep


# ---------------------------------------------------------------------------
# 3. Chebyshev line fit (the certificate)
# ---------------------------------------------------------------------------
def _chebyshev_line(t, y, u) -> Tuple[float, float, float]:
    """(slope, intercept, s): minimise s s.t. |m t_i + c - y_i| <= u_i (1 + s).

    ``s <= 0`` means a line exists that rounds back to every published value.
    """
    n = len(t)
    if n == 2:
        m = (y[1] - y[0]) / (t[1] - t[0])
        return float(m), float(y[0] - m * t[0]), -1.0
    from scipy.optimize import linprog
    # variables: m, c, s
    t0 = float(np.mean(t))                      # centre for conditioning
    tc = t - t0
    A = np.zeros((2 * n, 3))
    A[:n, 0] = tc;  A[:n, 1] = 1.0;  A[:n, 2] = -u
    A[n:, 0] = -tc; A[n:, 1] = -1.0; A[n:, 2] = -u
    b = np.concatenate([y + u, -y + u])
    res = linprog(np.array([0.0, 0.0, 1.0]), A_ub=A, b_ub=b,
                  bounds=[(None, None), (None, None), (-1.0, None)], method="highs")
    if not res.success:
        # numerically hopeless piece: fall back to the chord and report failure
        m = (y[-1] - y[0]) / (t[-1] - t[0])
        return float(m), float(y[0] - m * t[0]), float("inf")
    m, c, s = res.x
    return float(m), float(c - m * t0), float(s)




# ---------------------------------------------------------------------------
# 4. Assay-event recovery
# ---------------------------------------------------------------------------
@dataclass
class AssayEvents:
    """Recovered laboratory assays.

    Attributes
    ----------
    row : int array
        The grid row whose process measurements ``x`` describe this assay: the
        last hourly observation at or before the sampling instant ``t*``.  This
        keeps the feature vector causal with respect to the sample.  Rows are
        non-decreasing; two assays less than an hour apart may share a row.
    t : float array
        Recovered assay time, hours on the frame's clock (fractional in general).
    value : float array
        Recovered assay value ``A_k`` -- the vertex of the piecewise-linear
        function, NOT the published ``y`` at any grid row (except by coincidence
        when the assay landed exactly on the hour).
    kind : object array of {"on_grid", "straddle", "ambiguous", "boundary"}
        ``boundary`` events are the ends of a contiguous run.  They are not
        assays -- the run simply starts mid-segment -- and callers should drop
        them.
    interp_mask : bool array, length n
        True where the published ``y`` at that row is a pure interpolation
        artefact (i.e. no assay landed on that hour).
    stats : dict
        Includes ``certificate_s`` (max Chebyshev slack over retained pieces;
        ``<= 0`` proves the piecewise-linear model reproduces every row).
    """
    row: np.ndarray
    t: np.ndarray
    value: np.ndarray
    kind: np.ndarray
    interp_mask: np.ndarray
    pieces: List[Tuple[int, int]] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.row)

    @property
    def is_assay(self) -> np.ndarray:
        return self.kind != "boundary"

    def subset(self, keep: np.ndarray) -> "AssayEvents":
        keep = np.asarray(keep, dtype=bool)
        return AssayEvents(
            row=self.row[keep], t=self.t[keep], value=self.value[keep],
            kind=self.kind[keep], interp_mask=self.interp_mask,
            pieces=self.pieces, stats=dict(self.stats),
        )


def recover_assay_events(
    t_hours: np.ndarray,
    y: np.ndarray,
    *,
    float32: bool = False,
    tol_mult: float = DEFAULT_TOL_MULT,
    max_gap_hours: float = MAX_GAP_HOURS,
    collapse_straddle: bool = True,
    certify: bool = True,
    check_quantization: bool = True,
    name: str = "y",
) -> AssayEvents:
    """Invert the interpolation and return the real assay events.

    Parameters
    ----------
    t_hours : hours on the frame's clock, strictly increasing
    y : published impurity column
    float32 : True for the training file only
    tol_mult : headroom above the exact collinearity bound (1.0 is the bound)
    collapse_straddle : merge each 2-row chord into the single off-grid assay
        that produced it.  Setting this False reproduces the double-counting
        that any pointwise detector suffers, and is used by the tests.
    certify : run the per-piece Chebyshev LP (``stats['certificate_s']``)
    """
    t = np.asarray(t_hours, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError("t_hours and y must be 1-D arrays of equal length")
    if np.any(np.diff(t) <= 0) or not np.all(np.isfinite(t)):
        raise ValueError("t_hours must be finite and strictly increasing")
    if check_quantization:
        assert_quantization(y, float32=float32, name=name)

    u = point_tolerance(y, float32)
    n = len(y)
    all_pieces: List[Tuple[int, int]] = []
    times: List[float] = []
    values: List[float] = []
    kinds: List[str] = []
    cert_s = -np.inf
    n_cert_fail = 0
    counts = {"on_grid": 0, "straddle": 0, "ambiguous": 0, "boundary": 0, "fallback": 0}
    straddle_frac: List[float] = []

    for lo, hi in _contiguous_runs(t, max_gap_hours):
        hi -= 1                                                  # inclusive
        if hi <= lo:                                             # isolated sample
            times.append(t[lo]); values.append(y[lo]); kinds.append("boundary")
            counts["boundary"] += 1
            continue
        pieces = _segment_run(t, y, u, lo, hi, tol_mult)
        all_lines = [_lsq_line(t[a:b + 1], y[a:b + 1]) for a, b in pieces]
        keep = (_drop_straddle_chords(pieces, all_lines, t, y, u) if collapse_straddle
                else [True] * len(pieces))
        kept = [p for p, k in zip(pieces, keep) if k]
        lines = [l for l, k in zip(all_lines, keep) if k]
        gaps = [kept[j + 1][0] - kept[j][1] for j in range(len(kept) - 1)]
        if any(g > 1 for g in gaps):
            raise AssertionError("straddle collapse left a hole between retained pieces")
        all_pieces.extend(kept)

        if certify:
            for a, b in kept:
                s = _chebyshev_line(t[a:b + 1], y[a:b + 1], u[a:b + 1])[2]
                cert_s = max(cert_s, s)
                n_cert_fail += int(not np.isfinite(s) or s > 1e-9)

        # run start: the segment is already in progress, this is not an assay
        times.append(float(t[lo])); values.append(float(lines[0][0] * t[lo] + lines[0][1]))
        kinds.append("boundary"); counts["boundary"] += 1

        for j in range(len(kept) - 1):
            (a1, b1), (a2, b2) = kept[j], kept[j + 1]
            gap = a2 - b1                                # 0 = shared row, 1 = dropped chord
            if gap == 0:
                # the pieces meet on the hour: the published value IS the assay
                ts_, A_, kind = float(t[b1]), float(y[b1]), "on_grid"
            else:
                lo_t, hi_t = float(t[b1]), float(t[a2])
                w = _straddle_position(lines[j], lines[j + 1], lo_t, hi_t,
                                       y[b1], y[a2], u[b1], u[a2])
                if w is None:                            # unreachable: the chord was kept
                    counts["fallback"] += 1
                    w, kind = 0.5, "ambiguous"
                else:
                    kind = "straddle"
                    straddle_frac.append(float(w))
                ts_ = lo_t + w * (hi_t - lo_t)
                (mL, cL), (mR, cR) = lines[j], lines[j + 1]
                A_ = 0.5 * ((mL * ts_ + cL) + (mR * ts_ + cR))
            times.append(ts_); values.append(A_); kinds.append(kind)
            counts[kind] += 1

        times.append(float(t[hi])); values.append(float(lines[-1][0] * t[hi] + lines[-1][1]))
        kinds.append("boundary"); counts["boundary"] += 1

    t_ev = np.asarray(times, dtype=float)
    order = np.argsort(t_ev, kind="stable")
    t_ev = t_ev[order]
    v_ev = np.asarray(values, dtype=float)[order]
    k_ev = np.asarray(kinds, dtype=object)[order]
    # impurity is non-negative; the published column contains exact zeros, and a
    # least-squares line through a run of them lands a few 1e-8 below zero.
    n_clamped = int(np.sum((v_ev < 0.0) & (v_ev > -1e-6)))
    v_ev = np.where((v_ev < 0.0) & (v_ev > -1e-6), 0.0, v_ev)
    row = np.clip(np.searchsorted(t, t_ev + 1e-6, side="right") - 1, 0, n - 1)

    # a published row is an assay value only if an assay landed on that hour
    interp = np.ones(n, dtype=bool)
    on_hour = np.abs(t_ev - t[row]) < 1e-6
    interp[row[on_hour]] = False

    ev = AssayEvents(
        row=row, t=t_ev, value=v_ev, kind=k_ev, interp_mask=interp, pieces=all_pieces,
        stats={
            "n_rows": float(n),
            "n_events": float(len(t_ev)),
            "n_assays": float(int(np.sum(k_ev != "boundary"))),
            "n_pieces": float(len(all_pieces)),
            "n_interp_rows": float(int(interp.sum())),
            "n_on_grid": float(counts["on_grid"]),
            "n_straddle": float(counts["straddle"]),
            "n_ambiguous": float(counts["ambiguous"]),
            "n_boundary": float(counts["boundary"]),
            "n_fallback": float(counts["fallback"]),
            "n_clamped_negative": float(n_clamped),
            "median_straddle_frac": float(np.median(straddle_frac)) if straddle_frac else float("nan"),
            "certificate_s": float(cert_s) if certify and np.isfinite(cert_s) else float("nan"),
            "n_pieces_uncertified": float(n_cert_fail),
            "tol_mult": float(tol_mult),
        },
    )
    if np.any(np.diff(ev.t) <= 0):
        raise AssertionError("recovered assay times are not strictly increasing")
    return ev


# ---------------------------------------------------------------------------
# 5. Round-trip verification
# ---------------------------------------------------------------------------
def _round_sigfigs(y: np.ndarray, sigfigs: int = SIGFIGS) -> np.ndarray:
    q = quantum(y, sigfigs)
    return np.round(y / q) * q


def reconstruct_from_events(
    t_hours: np.ndarray,
    events: AssayEvents,
    *,
    float32: bool = False,
    max_gap_hours: float = MAX_GAP_HOURS,
) -> np.ndarray:
    """Re-interpolate the recovered assays onto the grid and re-format them."""
    t = np.asarray(t_hours, dtype=float)
    out = np.full(len(t), np.nan)
    for lo, hi in _contiguous_runs(t, max_gap_hours):
        sel = (events.t >= t[lo] - 1e-9) & (events.t <= t[hi - 1] + 1e-9)
        if sel.sum() < 2:
            continue
        out[lo:hi] = np.interp(t[lo:hi], events.t[sel], events.value[sel])
    if float32:
        out = np.float32(out).astype(float)
    return _round_sigfigs(out)


def verify_roundtrip(
    t_hours: np.ndarray,
    y: np.ndarray,
    events: AssayEvents,
    *,
    float32: bool = False,
    max_gap_hours: float = MAX_GAP_HOURS,
) -> Dict[str, float]:
    """Exactness of the reconstruction, per published row."""
    rec = reconstruct_from_events(t_hours, events, float32=float32, max_gap_hours=max_gap_hours)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(rec)
    # the quantum of an exact zero is undefined; floor it at the finest one the
    # 6-significant-figure format can produce for a value of order 1e-3
    q = np.maximum(np.maximum(quantum(y), quantum(rec)), 1e-8)[ok]
    off = np.abs(rec[ok] - y[ok]) / q
    return {
        "n": float(ok.sum()),
        "exact_frac": float(np.mean(off < 0.5)),
        "within_1q_frac": float(np.mean(off <= 1.0 + 1e-9)),
        "within_2q_frac": float(np.mean(off <= 2.0 + 1e-9)),
        "max_off_quanta": float(off.max()) if off.size else 0.0,
        "max_abs_error": float(np.abs(rec[ok] - y[ok]).max()) if off.size else 0.0,
        "n_not_exact": float(int(np.sum(off >= 0.5))),
    }


def tolerance_plateau(t_hours, y, mults=(1.0, 1.2, 1.5, 2.0, 3.0), **kw) -> Dict[float, int]:
    """Assay count as a function of the tolerance headroom (acceptance #4)."""
    kw.setdefault("certify", False)
    return {float(m): int(recover_assay_events(t_hours, y, tol_mult=float(m), **kw).stats["n_assays"])
            for m in mults}


def segmentation_density(t_hours, y, **kw) -> float:
    """Pieces per row.  A rounded piecewise-linear column gives a small number;
    an un-interpolated signal gives ~1.  Used as a negative control."""
    kw.setdefault("certify", False)
    ev = recover_assay_events(t_hours, y, **kw)
    return float(ev.stats["n_pieces"]) / float(ev.stats["n_rows"])


# ---------------------------------------------------------------------------
# 6. The buggy detector, retained so the tests can demonstrate the failure
# ---------------------------------------------------------------------------
def legacy_interp_mask(y: np.ndarray, thresh: float = 1e-10) -> np.ndarray:
    """``data_loaders.py:184`` as of 2026-07-09.  Do not use; see module docstring."""
    y = np.asarray(y, dtype=float)
    m = np.zeros(len(y), dtype=bool)
    m[1:-1] = np.abs(np.diff(y, 2)) < thresh
    return m


__all__ = [
    "SIGFIGS", "MAX_GAP_HOURS", "DEFAULT_TOL_MULT",
    "quantum", "format_slack", "point_tolerance", "assert_quantization",
    "AssayEvents", "recover_assay_events",
    "reconstruct_from_events", "verify_roundtrip", "tolerance_plateau",
    "segmentation_density", "legacy_interp_mask",
]
