"""Sparse-laboratory feedback simulation for the FCC reconstruction.

The FCC target (LCC yield) is online-measured at 10-minute cadence and is
therefore fully observed, which makes trivial persistence near-perfect and
removes any genuine soft-sensor problem. To turn FCC into a real
sparse-label soft-sensor task we MASK the target onto a simulated
laboratory schedule:

  - x (process variables) stay available at the native 10-min cadence;
  - y is "sampled" only every L steps (lab sampling interval);
  - a lab result "returns" D steps after it is sampled (reporting delay);
  - at time t the latest available lab value is y_s with s a lab-sample
    time and s + D <= t;
  - the base model is trained only on the surviving (sampled) labels;
  - the full hidden y is used for SCORING ONLY, never for training/tuning.

persistence baseline:   yhat_pers(t) = latest returned lab value
base alone:             yhat_base(t) = model.predict(x_t)   (x->y, dense)
base + ARRC:            corrector driven by the returned-lab residuals

Two time scales L and D must NOT be collapsed into a single k; they are
distinct in a real plant (how often you sample vs how long until the assay
comes back).

ANTI-SELECTION-BIAS INVARIANT: the lab schedule is a function of TIME ONLY
(n, L, schedule type, seed). It never depends on the y values. This module
takes y only to (a) read returned lab values and (b) score; the schedule
generator never sees y.

Protocol in brief:
  README.md, "Evaluation protocol in brief".
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _as_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


# ---------------------------------------------------------------------------
# 1. Lab schedule generation (TIME-only; never sees y)
# ---------------------------------------------------------------------------
def make_lab_schedule(
    n: int,
    L: int,
    schedule: str = "regular",
    *,
    seed: int = 42,
    jitter_frac: float = 0.0,
    dow_intervals: Optional[np.ndarray] = None,
    offset: int = 0,
    p: Optional[float] = None,
) -> np.ndarray:
    """Boolean mask of length n marking which timesteps are lab-sampled.

    schedule:
      - "regular":     sample every L steps starting at `offset`.
      - "jittered":    regular grid perturbed by +/- jitter_frac*L steps
                       (seeded), to mimic irregular lab scheduling.
      - "dow_matched": inter-sample gaps drawn i.i.d. (seeded) from
                       `dow_intervals` (an array of real Dow lab-return
                       gaps measured in steps), reproducing Dow's empirical
                       sampling cadence on the FCC time axis.
      - "random_uniform": each timestep retained i.i.d. Bernoulli(p) (seeded,
                       TIME-only). `p` is the per-step lab-availability
                       probability; if None it defaults to 1/L. Models an
                       irregular lab returning a value with probability p each
                       step (expected retention p, mean gap ~1/p steps).
      - "block":       regular sampling every 3L/4 steps, interrupted by a
                       contiguous outage covering the last quarter of every
                       weekly cycle (1008 steps at 10-min cadence) -- a
                       maintenance-shutdown / long-gap pattern. The on-window
                       spacing is tightened so the MEAN gap stays ~L steps,
                       comparable with "regular" at the same L.

    The schedule is a pure function of (n, L, schedule, seed, jitter_frac,
    dow_intervals, offset, p) and NEVER of the target values.
    """
    n = int(n)
    L = max(1, int(L))
    mask = np.zeros(n, dtype=bool)

    if schedule == "regular":
        idx = np.arange(offset, n, L)
    elif schedule == "jittered":
        rng = np.random.default_rng(seed)
        base = np.arange(offset, n, L)
        jit = np.round(rng.uniform(-jitter_frac * L, jitter_frac * L, size=base.shape)).astype(int)
        idx = np.unique(np.clip(base + jit, 0, n - 1))
    elif schedule == "dow_matched":
        if dow_intervals is None or len(dow_intervals) == 0:
            raise ValueError("dow_matched schedule requires non-empty dow_intervals (gaps in steps)")
        dow_intervals = np.asarray(dow_intervals)
        rng = np.random.default_rng(seed)
        idx_list = []
        t = int(offset)
        while t < n:
            idx_list.append(t)
            gap = max(1, int(rng.choice(dow_intervals)))
            t += gap
        idx = np.array(idx_list, dtype=int)
    elif schedule == "random_uniform":
        prob = (1.0 / L) if p is None else float(p)
        prob = float(np.clip(prob, 1e-6, 1.0))
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(rng.uniform(0.0, 1.0, size=n) < prob)
        if idx.size == 0:                       # guarantee >=1 lab point
            idx = np.array([int(rng.integers(0, n))])
    elif schedule == "block":
        # Weekly cycle: labels every ceil(3L/4) steps during the first 75% of
        # each 1008-step cycle, then a contiguous outage for the last 25%
        # (~42 h at 10-min cadence). Mean gap ~= L steps. Pure time function.
        cycle = 1008
        on_len = int(round(0.75 * cycle))
        step = max(1, int(round(0.75 * L)))
        idx_list = []
        t = int(offset)
        while t < n:
            if (t % cycle) < on_len:
                idx_list.append(t)
                t += step
            else:                               # jump to the next cycle start
                t = ((t // cycle) + 1) * cycle
        idx = np.array(idx_list, dtype=int)
    else:
        raise ValueError(f"unknown schedule type: {schedule!r}")

    mask[idx] = True
    return mask


# ---------------------------------------------------------------------------
# 2. Returned-feedback indexing (causal: only s with s + D <= t)
# ---------------------------------------------------------------------------
def returned_source_index(mask: np.ndarray, D: int, n: Optional[int] = None) -> np.ndarray:
    """For each t, the index of the most recent lab sample returned by t.

    Returns an int array `src` of length n where
        src[t] = max{ s : mask[s] and s + D <= t }, or -1 if none.
    Strictly causal: a lab result sampled at s is only usable from t >= s+D.
    """
    mask = np.asarray(mask, dtype=bool)
    if n is None:
        n = len(mask)
    D = int(D)
    lab_times = np.flatnonzero(mask)
    if len(lab_times) == 0:
        return np.full(n, -1, dtype=int)
    cutoff = np.arange(n) - D                      # latest sample time usable at t
    pos = np.searchsorted(lab_times, cutoff, side="right") - 1
    src = np.where(pos >= 0, lab_times[np.clip(pos, 0, None)], -1)
    return src.astype(int)


def honest_eval_mask(mask: np.ndarray, D: int, n: Optional[int] = None) -> np.ndarray:
    """Boolean mask of timesteps that are NOT self-scored (score these only).

    A step t is *self-scored* when the most recent returned lab sample IS t
    itself (src[t] == t), which can happen only at D == 0 on a lab-sample step:
    the corrector is handed the true y_t and that same step would then be
    scored, trivially inflating accuracy (2026-06-27). This
    returns ``src < t``, i.e. keep every step whose feedback (if any) came from
    a strictly earlier sample, and keep warm-up steps (src == -1, no lab
    returned yet) since those are genuine hidden points. At D >= 1, src < t for
    all t, so the mask is all-True and scoring equals the full axis.
    """
    src = returned_source_index(mask, D, n)
    return src < np.arange(len(src))


# ---------------------------------------------------------------------------
# 3. Sparse persistence and sparse ARRC (full-axis predictions)
# ---------------------------------------------------------------------------
def sparse_persistence(
    y_full: np.ndarray,
    mask: np.ndarray,
    D: int,
    prior_lab_value: Optional[float] = None,
) -> np.ndarray:
    """yhat_pers[t] = latest returned lab value.

    Before the first lab result returns, fall back to `prior_lab_value`
    (the last labelled y carried over from the training tail). If that is
    None, the first returned lab value is used (mild, documented).
    """
    y_full = _as_1d(y_full)
    n = len(y_full)
    src = returned_source_index(mask, D, n)
    out = np.empty(n)
    have = src >= 0
    out[have] = y_full[src[have]]
    if (~have).any():
        if prior_lab_value is not None:
            out[~have] = float(prior_lab_value)
        elif have.any():
            out[~have] = float(y_full[src[have][0]])
        else:
            out[~have] = float(y_full[0])
    return out


def sparse_arrc(
    y_base_full: np.ndarray,
    y_full: np.ndarray,
    mask: np.ndarray,
    D: int,
    corrector,
) -> np.ndarray:
    """base + ARRC under sparse lab feedback (full-axis prediction).

    `corrector` must already be fitted (on the sparse training residuals).
    Only returned-lab residuals are read (s + D <= t), so no future/
    unlabelled target leaks in.
    """
    y_base_full = _as_1d(y_base_full)
    src = returned_source_index(mask, D, len(y_base_full))
    return corrector.apply_scheduled(y_base_full, _as_1d(y_full), src)


# ---------------------------------------------------------------------------
# 4. Metrics + full-axis evaluation
# ---------------------------------------------------------------------------
def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = _as_1d(y_true)
    y_pred = _as_1d(y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    std = float(np.std(y_true))
    return {
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0,
        "rmse": rmse,
        "nrmse": rmse / std if std > 1e-12 else float("nan"),
    }


def evaluate_sparse_lab(
    y_base_full: np.ndarray,
    y_full: np.ndarray,
    mask: np.ndarray,
    D: int,
    corrector,
    *,
    prior_lab_value: Optional[float] = None,
    eval_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Score base-alone / persistence / base+ARRC on the FULL time axis.

    The model predicts y_t at every step (x is dense); feedback for
    persistence/ARRC updates only at returned lab times. Scoring uses the
    full hidden y (ground truth). Pass `eval_mask` (e.g. the lab-sample
    points) to restrict scoring to a subset for the supplementary
    lab-point evaluation.
    """
    y_full = _as_1d(y_full)
    y_base_full = _as_1d(y_base_full)
    yhat_pers = sparse_persistence(y_full, mask, D, prior_lab_value)
    yhat_arrc = sparse_arrc(y_base_full, y_full, mask, D, corrector)

    def score(yp: np.ndarray) -> Dict[str, float]:
        if eval_mask is not None:
            return _metrics(y_full[eval_mask], yp[eval_mask])
        return _metrics(y_full, yp)

    return {
        "base": score(y_base_full),
        "persistence": score(yhat_pers),
        "arrc": score(yhat_arrc),
    }


__all__ = [
    "make_lab_schedule",
    "returned_source_index",
    "honest_eval_mask",
    "sparse_persistence",
    "sparse_arrc",
    "evaluate_sparse_lab",
]
