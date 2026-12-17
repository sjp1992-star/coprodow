"""Evaluate timing conditions on cached cells.

For every cached cell and timing condition this builds the deployment feedback
(sample times, base residuals at the sample times, arrival times), runs the
correction variants of `events.py`, and scores base / persistence / corrected
predictions on the released scoring support:

  Dow  every validation assay (all 628; no assay informs its own prediction)
  FCC  the released honest support at D = 0 (steps that are not themselves lab
       samples), kept FIXED for every delay so that delays are compared on the
       same time steps (paired).

The corrector calibration is the released one: RecursiveResidualCorrector
(mode='ema_adaptive', max_abs_adjust_sigma=18) fit on the cached OOF series,
giving alpha-hat, the initial state r0 and the output limit B = 18 sigma.
`ema_dcal` additionally re-selects alpha on the same OOF series with the same
timing model applied to the training samples (an independent random stream).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # package root (analysis/delay/delay_sim/..)
for _p in (os.path.join(PKG, "src"), os.path.dirname(HERE)):    # the study code; this package
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402

from delay_sim import events as E  # noqa: E402

ADJUST_SIGMA = 18.0
ALPHA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
UNIT_PER_HOUR = {"dow": 1.0, "fcc": 6.0}


def fit_released(y_oof, yb_oof):
    c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=ADJUST_SIGMA)
    with np.errstate(all="ignore"):
        c.fit(y_oof, yb_oof)
    clip = ADJUST_SIGMA * c.resid_std_ if (c.resid_std_ > 0) else None
    return c, float(c.ema_alpha), float(c.r0_), clip


def condition_rng(cell_seed: int, cond_id: int, rep: int, stream: int) -> np.random.Generator:
    """Independent, reproducible stream per (cell seed, condition, replicate, purpose).
    stream 0 = deployment arrivals, 1 = training arrivals (alpha re-selection)."""
    return np.random.default_rng([int(cell_seed), int(cond_id), int(rep), int(stream), 7106])


def arrivals_for(cond: dict, s: np.ndarray, process: str, rng, all_times=None):
    kind = cond["kind"]
    kw = dict(unit_per_hour=UNIT_PER_HOUR[process], rng=rng, loss=cond.get("loss", 0.0))
    if kind == "fixed":
        return E.make_arrivals(s, "fixed", hours=cond["hours"], **kw)
    if kind == "lognormal":
        return E.make_arrivals(s, "lognormal", median_h=cond["median_h"], sigma=cond["sigma"], **kw)
    if kind == "count":
        return E.make_arrivals(s, "count", count=cond["count"], sample_times_all=all_times, **kw)
    raise ValueError(kind)


def select_alpha_timed(t_oof, r_oof, cond, process, rng, grid=ALPHA_GRID, default=0.3):
    """`RecursiveResidualCorrector._select_ema_alpha` with the timing model applied.

    Same 70/30 split, same r0 and limit from the fit segment, same grid and loss;
    the only change is WHICH holdout residuals are usable at each holdout sample:
    those that have arrived (timing model `cond`) instead of all earlier ones.
    With a whole-interval delay of one sample (`count`=1) this is exactly the
    released selector (checked in tests).
    """
    r = np.asarray(r_oof, float)
    n = len(r)
    split = max(5, int(0.7 * n))
    if n - split < 3:
        return float(default)
    r0 = float(np.mean(r[:split]))
    sd = float(np.std(r[:split])) if split > 1 else 0.0
    clip = ADJUST_SIGMA * sd if sd > 0 else None
    th = np.asarray(t_oof, float)[split:]
    rv = r[split:]
    a = arrivals_for(cond, th, process, rng, all_times=th)
    fb = E.Feedback(s=th, e=rv, y=rv, a=a, pred_index=np.arange(len(th)))
    best, best_mse = float(default), np.inf
    for al in grid:
        out = E.run_correction(th, fb, "arrival", al, r0, clip)
        mse = float(np.mean((rv - out["adj"]) ** 2))
        if mse < best_mse:
            best, best_mse = float(al), mse
    return best


def delay_bound(cond: dict, process: str) -> float:
    """Upper bound on the turnaround (process units) that a bounds-based design
    would be given: the fixed delay, or the 99th percentile of the log-normal."""
    uph = UNIT_PER_HOUR[process]
    if cond["kind"] == "fixed":
        return float(cond["hours"]) * uph
    if cond["kind"] == "lognormal":
        return float(cond["median_h"]) * float(np.exp(2.326 * cond["sigma"])) * uph
    raise ValueError(cond["kind"])


def inflight_bound(cond: dict, t_train: np.ndarray, process: str) -> int:
    """Largest number of earlier results still in flight when a sample is drawn,
    tau_max = max_k #{j : s_k - d_max < s_j < s_k}, on the TRAINING schedule
    (known before deployment).  For the whole-interval protocol it is D - 1."""
    if cond["kind"] == "count":
        return int(cond["count"]) - 1
    d = delay_bound(cond, process)
    t = np.sort(np.asarray(t_train, float))
    if d <= 0 or len(t) < 2:
        return 0
    lo = np.searchsorted(t, t - d, side="right")       # first j with s_j > s_k - d
    hi = np.arange(len(t))                              # j < k
    return int(np.max(hi - lo).clip(min=0))


def bound_gain(alpha: float, tau_max: int) -> float:
    """Gain of the bounds-based closed-loop bias update: the released alpha,
    capped at 1/(tau_max + 1) so that the delayed loop
    D <- D + K (e - D_applied) stays stable for every delay pattern within the
    bound (discrete 3/2-type condition K (tau_max + 1) < 3/2; the cap mirrors the
    1/(N_max - N_min + 1) gain of Griesing-Scheiwe et al. 2020, Eq. 11)."""
    return float(min(alpha, 1.0 / (tau_max + 1.0)))


_TC = None


def _tc():
    """analysis/correctors/timestamped_correctors.py (another folder: TIMESTAMPED_CORRECTORS_DIR)."""
    global _TC
    if _TC is None:
        path = os.environ.get("TIMESTAMPED_CORRECTORS_DIR", os.path.join(PKG, "analysis", "correctors"))
        if path not in sys.path:
            sys.path.insert(0, path)
        import timestamped_correctors as tc  # noqa: E402
        _TC = tc
    return _TC


def fit_kalmans(t_oof_h, r_oof, r0, sd):
    """OU and random-walk Kalman bias models, fitted on the OOF series (hours)."""
    tc = _tc()
    clip = ADJUST_SIGMA * sd if sd > 0 else None
    kf_ou, info_ou = tc.fit_ou_kalman(t_oof_h, r_oof, mu=r0, clip=clip)
    kf_rw, info_rw = tc.fit_ou_kalman(t_oof_h, r_oof, mu=r0, half_lives=(), clip=clip)
    return {"kalman_ou": (kf_ou, info_ou), "kalman_rw": (kf_rw, info_rw)}


def metrics(y, p):
    m = sl._metrics(y, p)
    return m["r2"], m["rmse"]


def evaluate_cell(process: str, cell: dict, stream: dict, conds: List[dict],
                  variants=("arrival", "sampled", "newest", "closedloop", "closedloop_k1",
                            "naive_arrival", "ema_dcal"),
                  n_rep: int = 1, cell_seed: int = 0, extra_correctors=None,
                  keep_pred: bool = False, mte_override=None, score_mode: str = "released"
                  ) -> List[Dict]:
    """score_mode: 'released' = published support (FCC: non-lab steps of the
    released mask at D=0; Dow: all assays); 'full' = every step (the engine never
    lets a sample inform its own prediction, so this is honest at any delay)."""
    yte = stream["yte"]
    tte = stream["tte"]
    yb = cell["yb_te"]
    mte = (cell["mte"] if mte_override is None else mte_override).astype(bool)
    n = len(yte)
    s_idx = np.flatnonzero(mte)
    if process == "dow":
        pred_times = tte.astype(float)
        s = tte[s_idx].astype(float)
        score = np.ones(n, dtype=bool)
    else:
        pred_times = np.arange(n, dtype=float)
        s = s_idx.astype(float)
        score = sl.honest_eval_mask(mte, 0, n) if score_mode == "released" else np.ones(n, bool)
    e = yte[s_idx] - yb[s_idx]
    yl = yte[s_idx]
    c, alpha, r0, clip = fit_released(cell["y_oof"], cell["yb_oof"])
    t_oof = stream["ttr"][cell["tr_idx"][cell["oof_pos"]]]
    r_oof = cell["y_oof"] - cell["yb_oof"]
    yt = yte[score]
    r2_base, rmse_base = metrics(yt, yb[score])
    uph = UNIT_PER_HOUR[process]
    kalmans = None
    if any(v.startswith("kalman") for v in variants):
        kalmans = fit_kalmans(t_oof / uph, r_oof, r0, float(c.resid_std_))
    decay = None
    if any(v.startswith("decay_") for v in variants):
        a_d, hl_d, info_d = _tc().select_decaying_ema(t_oof / uph, r_oof)
        decay = (float(a_d), float(hl_d))
    gs_bounds = {}
    if any(v.startswith("gs17_") for v in variants):
        t_train = stream["ttr"][cell["tr_idx"]].astype(float)
        brk = 400.0 * uph if process == "dow" else np.inf     # Dow: one 495 h shutdown
        for kind in ("minmax", "q05_95"):
            gs_bounds[kind] = E.gs2020_bounds(t_train, kind, break_gap=brk)
    rows = []
    preds = {}
    for cond in conds:
        reps = n_rep if (cond["kind"] == "lognormal" or cond.get("loss", 0) > 0) else 1
        for rep in range(reps):
            rng = condition_rng(cell_seed, cond["id"], rep, 0)
            a = arrivals_for(cond, s, process, rng, all_times=s)
            fb = E.Feedback(s=s, e=e, y=yl, a=a, pred_index=s_idx)
            ooo = E.out_of_order_fraction(fb)
            lost = float(np.mean(~np.isfinite(a)))
            base_run = None
            for v in variants:
                aux = ""
                if v in ("arrival", "sampled", "newest", "closedloop"):
                    out = E.run_correction(pred_times, fb, v, alpha, r0, clip)
                    al = alpha
                elif v == "cl_boundgain":
                    t_train = stream["ttr"][cell["tr_idx"]].astype(float)
                    tau = inflight_bound(cond, t_train, process)
                    al = bound_gain(alpha, tau)
                    aux = f"tau_max={tau}"
                    out = E.run_correction(pred_times, fb, "closedloop", alpha, r0, clip, gain=al)
                elif v == "decay_newest":
                    # the age-decayed EMA under the released rule: fold only the newest returned sample
                    idx, tau = E.newest_sequence(pred_times, fb)
                    corr = _tc().ema_stream(pred_times / uph, fb.s[idx] / uph, fb.e[idx], tau / uph,
                                            alpha=decay[0], r0=r0, order="arrival",
                                            clip=clip, half_life=decay[1])
                    if base_run is None:
                        raise ValueError("put an EMA variant first")
                    out = dict(base_run, adj=np.asarray(corr, float))
                    al = decay[0]
                    aux = f"half_life_h={decay[1]:g}"
                elif v in ("decay_arrival", "decay_sample"):
                    a_k = np.maximum(fb.a, fb.s + 1e-7)
                    ok = np.isfinite(a_k)
                    corr = _tc().ema_stream(pred_times / uph, fb.s[ok] / uph, fb.e[ok], a_k[ok] / uph,
                                            alpha=decay[0], r0=r0, order=v.split("_")[1],
                                            clip=clip, half_life=decay[1])
                    if base_run is None:
                        raise ValueError("put an EMA variant first")
                    out = dict(base_run, adj=np.asarray(corr, float))
                    al = decay[0]
                    aux = f"half_life_h={decay[1]:g}"
                elif v in ("gs17_minmax", "gs17_q05_95"):
                    n_lo, n_hi = gs_bounds[v[5:]]
                    out = dict(base_run, **E.run_gs2020(pred_times, fb, n_lo, n_hi, r0, clip))
                    al = np.nan
                    aux = f"N={n_lo}..{n_hi}"
                elif v == "closedloop_k1":
                    out = E.run_correction(pred_times, fb, "closedloop", alpha, r0, clip, gain=1.0)
                    al = 1.0
                elif v == "naive_arrival":
                    out = E.run_correction(pred_times, fb, "arrival", 1.0, r0, clip)
                    al = 1.0
                elif v == "ema_dcal":
                    rng_tr = condition_rng(cell_seed, cond["id"], rep, 1)
                    al = select_alpha_timed(t_oof, r_oof, cond, process, rng_tr, default=0.3)
                    out = E.run_correction(pred_times, fb, "arrival", al, r0, clip)
                elif v in ("kalman_ou", "kalman_rw"):
                    kf, info = kalmans[v]
                    # never let a sample inform its own prediction (s_j < tau)
                    a_k = np.maximum(fb.a, fb.s + 1e-7)
                    ok = np.isfinite(a_k)
                    corr = kf.predict_stream(pred_times / uph, fb.s[ok] / uph, fb.e[ok],
                                             arrival_times=a_k[ok] / uph)
                    out = dict(base_run) if base_run is not None else None
                    if out is None:
                        raise ValueError("put an EMA variant first")
                    out = dict(out, adj=np.asarray(corr, float))
                    al = float(info.get("half_life", np.nan))
                elif extra_correctors and v in extra_correctors:
                    out = extra_correctors[v](pred_times=pred_times, fb=fb, cell=cell,
                                              stream=stream, t_oof=t_oof, r_oof=r_oof,
                                              cond=cond, process=process)
                    al = np.nan
                else:
                    raise ValueError(v)
                if base_run is None:
                    base_run = out
                pc = yb + out["adj"]
                r2, rmse = metrics(yt, pc[score])
                if v == variants[0]:
                    pers = E.persistence_from(out["newest_y"], cell["prior"])
                    r2_p, rmse_p = metrics(yt, pers[score])
                    mse_p = float(np.mean((yt - pers[score]) ** 2))
                    age = (pred_times - out["newest_s"])[score]
                    age_h = float(np.nanmean(age)) / UNIT_PER_HOUR[process]
                    age_med_h = float(np.nanmedian(age)) / UNIT_PER_HOUR[process]
                mse_c = float(np.mean((yt - pc[score]) ** 2))
                rows.append(dict(cond_id=cond["id"], cond=cond["name"], kind=cond["kind"],
                                 rep=rep, variant=v, alpha=al, alpha_released=alpha, aux=aux,
                                 r2=round(r2, 6), rmse=round(rmse, 6),
                                 persistence_r2=round(r2_p, 6), base_r2=round(r2_base, 6),
                                 margin_vs_pers=round(r2 - r2_p, 6),
                                 skill_vs_pers=round(1.0 - mse_c / mse_p, 6),
                                 age_mean_h=round(age_h, 4), age_median_h=round(age_med_h, 4),
                                 out_of_order=round(ooo, 5), lost=round(lost, 5),
                                 n_score=int(score.sum()), n_samples=int(len(s))))
                if keep_pred and rep == 0:
                    preds[(cond["id"], v)] = pc.astype(np.float32)
    return (rows, preds) if keep_pred else rows
