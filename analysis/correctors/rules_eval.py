#!/usr/bin/env python3
"""Evaluation: every correction rule, persistence and the age baselines on cached cells.

For each cached canonical cell (rules_cells.py) this script rebuilds the canonical
correctors exactly as the study's runners do, adds the further rules, and scores
all of them on the canonical honest evaluation mask (same steps, same returned
values, same delays for every rule):

  canonical : static, persistence, ema_adaptive (training-calibrated EMA), naive,
              mean_bias, ema (alpha 0.3), ar1, ar1_huber, qin_obl,
              constK_0.83, constK_0.74 (Qin's tuned constants)
  age       : mr_persistence  (model-free: last value relaxes to the training mean;
                               rate by least squares on the surviving training labels)
              mf_kalman       (model-free OU Kalman on y, ML on the training labels)
              kalman_ou       (base + OU bias Kalman, ML on the OOF residuals, mu = Delta^(0))
              kalman_rw       (same, random walk forced: theta = 0)
  ablation  : kalman_mse      (OU Kalman with half-life and q/r chosen like alpha-hat, by holdout
                               MSE on the canonical 70/30 OOF split, instead of maximum likelihood)
              ema_decay       (Algorithm 1 whose correction relaxes to Delta^(0) with the age of
                               the newest result = the OU Kalman with its gain fixed; alpha and
                               half-life selected jointly on the canonical 70/30 OOF split)
  gain      : rolling_W{25,50,100,200,all}  (alpha re-selected online, window of W returns;
                                             W=50 declared primary before any result was seen)
              trigg_leach     (adaptive response rate, beta 0.2)

Outputs (one set per process / schedule family):
  rows   CSV   one row per (cell, rule): R2, RMSE, MSE, skill vs persistence, fitted parameters
  agebin NPZ   per cell: SSE and counts by (time block x feedback-age bin) for every rule,
               for the age curves and their block bootstrap
Dow thinning: with --dow-thin, every k-th validation assay returns (k = 1,2,3,4,6,
all k phases), scored on ALL validation assays (a common set: each assay is predicted
before its own result could return, D = 1), alpha-hat re-selected on the training OOF
series thinned the same way, Kalman / MR refitted on the same thinned series.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")   # the study code; HERE: this folder
sys.path[:0] = [p for p in (SRC, HERE) if p not in sys.path]

import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402
import timestamped_correctors as tc  # noqa: E402

ADJUST_SIGMA = 18.0
CANON_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
CONST_K = {"constK_0.83": 0.83, "constK_0.74": 0.74}
ROLL_WINDOWS = {"rolling_W25": 25, "rolling_W50": 50, "rolling_W100": 100,
                "rolling_W200": 200, "rolling_Wall": None}
RULES = (["static", "persistence"] + CANON_MODES + list(CONST_K) + ["ema_held", "ema_schedmatch"] +
         ["mr_persistence", "mf_kalman", "kalman_ou", "kalman_rw", "kalman_mse", "ema_decay"] + list(ROLL_WINDOWS) +
         ["trigg_leach"])
#: feedback-age bin edges in hours; the last column of the age arrays is "no return yet"
AGE_EDGES = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, np.inf])
N_BINS = len(AGE_EDGES) - 1


def age_bin(age):
    b = np.searchsorted(AGE_EDGES, age, side="right") - 1
    b = np.clip(b, 0, N_BINS - 1)
    return np.where(np.isfinite(age), b, N_BINS)      # N_BINS = no return yet


def select_alpha_schedule_matched(resid, k, grid=tc.CANON_ALPHA_GRID):
    """alpha for a deployment in which only every k-th result returns, chosen on the
    full (dense) training OOF series: canonical 70/30 split, but in the holdout the
    state is updated only with every k-th residual while EVERY residual is scored
    with the state built from earlier updates -- the deployment rule of the thinned
    Dow schedule scored on all assays.  k = 1 is the canonical selection."""
    resid = np.asarray(resid, float)
    n = len(resid)
    split = max(5, int(0.7 * n))
    if n - split < 3:
        return 0.3
    r0 = float(np.mean(resid[:split]))
    best_a, best = 0.3, np.inf
    for a in grid:
        st = r0
        sse = 0.0
        for j, r in enumerate(resid[split:]):
            e = r - st
            sse += e * e
            if j % k == 0:
                st = a * r + (1.0 - a) * st
        if sse < best:
            best, best_a = sse, a
    return float(best_a)


def corrector_bank(y_oof, yb_oof):
    cs = {}
    with np.errstate(all="ignore"):
        for mode in CANON_MODES:
            c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
            c.fit(y_oof, yb_oof)
            cs[mode] = c
        for name, k in CONST_K.items():
            c = RecursiveResidualCorrector(mode="ema", ema_alpha=k, max_abs_adjust_sigma=ADJUST_SIGMA)
            c.fit(y_oof, yb_oof)
            cs[name] = c
    return cs


def predict_all(yb_te, yte, mte, D, times_te, y_oof, yb_oof, t_oof, ytr_lab, t_lab,
                prior, prior_age, held=None, schedmatch=None):
    """Predictions of every rule on the deployment axis + fitted parameters.

    ``held = (alpha, r0, resid_std)``: the EMA with alpha-hat held at the native-cadence
    value (the paper's Dow thinning protocol); None -> this cell's own fit (then
    ``ema_held`` equals ``ema_adaptive``)."""
    n_te = len(yte)
    src = sl.returned_source_index(mte, D, n_te)
    preds = {"static": yb_te, "persistence": sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)}
    cs = corrector_bank(y_oof, yb_oof)
    with np.errstate(all="ignore"):
        for name, c in cs.items():
            preds[name] = sl.sparse_arrc(yb_te, yte, mte, D, c)
    c_ref = cs["ema_adaptive"]
    r0, sd = float(c_ref.r0_), float(c_ref.resid_std_)
    h_alpha, h_r0, h_sd = (float(c_ref.ema_alpha), r0, sd) if held is None else held
    c_h = RecursiveResidualCorrector(mode="ema", ema_alpha=h_alpha, max_abs_adjust_sigma=ADJUST_SIGMA)
    c_h.r0_, c_h.resid_std_ = h_r0, h_sd
    preds["ema_held"] = sl.sparse_arrc(yb_te, yte, mte, D, c_h)
    # schedule-matched alpha (thinning only): schedmatch = (alpha, r0, resid_std)
    if schedmatch is None:
        preds["ema_schedmatch"] = preds["ema_adaptive"]
        sm_alpha = float(c_ref.ema_alpha)
    else:
        c_m = RecursiveResidualCorrector(mode="ema", ema_alpha=schedmatch[0], max_abs_adjust_sigma=ADJUST_SIGMA)
        c_m.r0_, c_m.resid_std_ = schedmatch[1], schedmatch[2]
        preds["ema_schedmatch"] = sl.sparse_arrc(yb_te, yte, mte, D, c_m)
        sm_alpha = float(schedmatch[0])
    clip = ADJUST_SIGMA * sd if sd > 0 else None
    resid_oof = np.asarray(y_oof, float) - np.asarray(yb_oof, float)
    fits = {"alpha_hat": float(c_ref.ema_alpha), "alpha_schedmatch": sm_alpha, "r0": r0, "resid_std": sd,
            "ar1_phi": float(cs["ar1"].phi_), "ar1_b": float(cs["ar1"].intercept_)}

    # model-free mean-reverting persistence
    mr = tc.MeanRevertingPersistence().fit(t_lab, ytr_lab)
    have = src >= 0
    last = np.where(have, yte[np.clip(src, 0, None)], prior)
    age = tc.feedback_age(src, times_te)
    age_mr = np.where(have, age, prior_age)
    preds["mr_persistence"] = mr.predict(last, age_mr)
    fits.update({"mr_mu": mr.mu, "mr_half_life_h": mr.half_life})

    # model-free OU Kalman on y itself (base = 0)
    kf_mf, info_mf = tc.fit_ou_kalman(t_lab, ytr_lab)
    zero = np.zeros(n_te)
    # its prior before the first return: the last training label propagated over prior_age
    p_mf = tc.run_kalman_scheduled(kf_mf, zero, yte, src, times_te)
    if (~have).any():
        kf_mf.reset()
        kf_mf.update(0.0, prior)
        for t in np.flatnonzero(~have):
            p_mf[t] = kf_mf.predict(prior_age[t] if np.ndim(prior_age) else prior_age)[0]
    preds["mf_kalman"] = p_mf
    fits.update({"mfk_half_life_h": info_mf["half_life"], "mfk_lambda": info_mf["lambda"],
                 "mfk_r": info_mf["r"]})

    # model-based Kalman for the bias (OU, and the random walk forced)
    kf, info = tc.fit_ou_kalman(t_oof, resid_oof, mu=r0, clip=clip)
    preds["kalman_ou"] = tc.run_kalman_scheduled(kf, yb_te, yte, src, times_te)
    fits.update({"kou_half_life_h": info["half_life"], "kou_lambda": info["lambda"],
                 "kou_q": info["q"], "kou_r": info["r"], "kou_loglik": info["loglik"],
                 "kou_stat_sd": info["stationary_sd"]})
    kf_rw, info_rw = tc.fit_ou_kalman(t_oof, resid_oof, mu=r0, half_lives=(), clip=clip)
    preds["kalman_rw"] = tc.run_kalman_scheduled(kf_rw, yb_te, yte, src, times_te)
    fits.update({"krw_lambda": info_rw["lambda"], "krw_loglik": info_rw["loglik"]})

    # ablation: the same OU Kalman with (half-life, q/r) chosen by holdout MSE instead of ML
    hl_m, lam_m, info_m = tc.select_kalman_mse(t_oof, resid_oof, max_abs_adjust_sigma=ADJUST_SIGMA)
    r_m = float(np.var(resid_oof)) if np.var(resid_oof) > 0 else 1.0
    kf_m = tc.TimestampedKalmanBias(mu=r0, theta=(math.log(2.0) / hl_m if np.isfinite(hl_m) else 0.0),
                                    q=lam_m * r_m, r=r_m, clip=clip)
    preds["kalman_mse"] = tc.run_kalman_scheduled(kf_m, yb_te, yte, src, times_te)
    fits.update({"kmse_half_life_h": hl_m, "kmse_lambda": lam_m})

    # ablation: constant-gain OU filter = EMA with mean reversion of the correction
    a_d, hl_d, info_d = tc.select_decaying_ema(t_oof, resid_oof, max_abs_adjust_sigma=ADJUST_SIGMA)
    if info_d["alpha_inf"] != fits["alpha_hat"]:
        print(f"[WARN] decaying-EMA inf column alpha {info_d['alpha_inf']} != alpha-hat {fits['alpha_hat']}",
              flush=True)
    dec = tc.DecayingEMA(alpha=a_d, half_life=hl_d, mu=r0, clip=clip)
    preds["ema_decay"] = tc.run_decaying_ema_scheduled(dec, yb_te, yte, src, times_te)
    fits.update({"edec_alpha": a_d, "edec_half_life_h": hl_d,
                 "edec_holdout_gain": 1.0 - info_d["mse"] / info_d["mse_inf"] if info_d["mse_inf"] > 0 else 0.0})

    # online re-selection of alpha (bank of EMAs), and Trigg-Leach
    for name, W in ROLL_WINDOWS.items():
        rule = tc.RollingAlphaEMA(window=W, clip=clip)
        rule.warm_up(resid_oof, r0=r0)
        a_start = rule.alpha
        preds[name] = tc.run_online_scheduled(rule, yb_te, yte, src)
        path = np.asarray(rule.alpha_path) if rule.alpha_path else np.array([a_start])
        fits[f"{name}_alpha_start"] = a_start
        fits[f"{name}_alpha_mean"] = float(path.mean())
        fits[f"{name}_alpha_sd"] = float(path.std())
        fits[f"{name}_switches"] = int(np.sum(np.diff(path) != 0)) if len(path) > 1 else 0
        fits[f"{name}_frac_at_hat"] = float(np.mean(np.isclose(path, fits["alpha_hat"])))
    tl = tc.TriggLeachEMA(beta=0.2, clip=clip)
    tl.warm_up(resid_oof, r0=r0)
    preds["trigg_leach"] = tc.run_online_scheduled(tl, yb_te, yte, src)
    fits["tl_alpha_mean"] = float(np.mean(tl.alpha_path)) if tl.alpha_path else float("nan")
    return preds, src, age, fits


def score(preds, yte, ev, age, blocks, n_blocks):
    """Overall metrics per rule + SSE/count by (block, age bin)."""
    yt = yte[ev]
    mse_p = float(np.mean((yt - preds["persistence"][ev]) ** 2))
    var = float(np.var(yt))
    out = {}
    b_ev = blocks[ev]
    g_ev = age_bin(age[ev])
    idx = b_ev * (N_BINS + 1) + g_ev
    cnt = np.bincount(idx, minlength=n_blocks * (N_BINS + 1)).reshape(n_blocks, N_BINS + 1)
    sy = np.bincount(idx, weights=yt, minlength=n_blocks * (N_BINS + 1)).reshape(n_blocks, N_BINS + 1)
    syy = np.bincount(idx, weights=yt * yt, minlength=n_blocks * (N_BINS + 1)).reshape(n_blocks, N_BINS + 1)
    sse = np.zeros((len(RULES), n_blocks, N_BINS + 1))
    for ri, name in enumerate(RULES):
        err2 = (yt - preds[name][ev]) ** 2
        mse = float(np.mean(err2))
        out[name] = {"r2": 1.0 - mse / var if var > 0 else float("nan"), "mse": mse,
                     "rmse": math.sqrt(mse), "skill_vs_pers": 1.0 - mse / mse_p}
        sse[ri] = np.bincount(idx, weights=err2, minlength=n_blocks * (N_BINS + 1)).reshape(
            n_blocks, N_BINS + 1)
    return out, cnt, sse, sy, syy


def run_process(a):
    cache = os.path.join(a.cache, a.process)
    meta = dict(np.load(os.path.join(cache, f"{a.process}_meta.npz")))
    yte, ytr = meta["yte"], meta["ytr"]
    n_te, n_tr = len(yte), len(ytr)
    if a.process == "fcc":
        times_te = np.arange(n_te) / 6.0
        n_val = int(meta["n_val"])
        block_len = 144                                # one day of 10-min steps
        blocks = np.arange(n_te) // block_len
    else:
        times_te = meta["t_val"].astype(float)
        blocks = ((times_te - times_te[0]) // 168.0).astype(int)   # one week
    n_blocks = int(blocks.max()) + 1
    files = sorted(glob.glob(os.path.join(cache, f"{a.process}_*_*_*.npz")))
    files = [f for f in files if not f.endswith("_meta.npz")]
    tag = a.process + ("_thin" if a.dow_thin else "")
    out_csv = os.path.join(a.out, f"rows_{tag}.csv")
    out_npz_dir = os.path.join(a.out, f"agebins_{tag}")
    os.makedirs(out_npz_dir, exist_ok=True)
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(map(tuple, prev[["base_model", "seed", "param", "k", "phase"]].astype(str).values.tolist()))
    header = os.path.exists(out_csv)
    t0 = time.time()
    for f in files:
        _, base, seed, param = os.path.basename(f)[:-4].split("_", 3)
        if a.bases and base not in a.bases:
            continue
        if a.levels and float(param) not in a.levels:
            continue
        z = dict(np.load(f))
        yb_te, mte, tr_idx = z["yb_te"], z["mte"], z["tr_idx"]
        y_oof, yb_oof = z["y_oof"], z["yb_oof"]
        n_oof = len(y_oof)
        D = int(z["D"])
        if a.process == "fcc":
            t_oof = tr_idx[-n_oof:] / 6.0
            t_lab = tr_idx / 6.0
            ytr_lab = ytr[tr_idx]
            prior_age = (n_tr + n_val - tr_idx[-1]) / 6.0 + times_te   # age of the last training label
        else:
            t_oof = meta["t_train"][tr_idx][-n_oof:]
            t_lab = meta["t_train"][tr_idx]
            ytr_lab = ytr[tr_idx]
            prior_age = np.full(n_te, np.inf)                           # separate clocks: unknown gap
        variants = [(1, 0)]
        held = None
        if a.dow_thin:
            c_nat = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=ADJUST_SIGMA)
            c_nat.fit(y_oof, yb_oof)
            held = (float(c_nat.ema_alpha), float(c_nat.r0_), float(c_nat.resid_std_))
            variants = [(k, ph) for k in (1, 2, 3, 4, 6) for ph in range(k)]
        for (k, ph) in variants:
            key = (base, seed, param, str(k), str(ph))
            if key in done:
                continue
            ct = time.time()
            if a.dow_thin:
                m_use = (np.arange(n_te) % k) == ph
                sel = slice(0, None, k)
                yo, ybo, to = y_oof[sel], yb_oof[sel], t_oof[sel]
                tl_, yl_ = t_lab[::k], ytr_lab[::k]
            else:
                m_use = mte
                yo, ybo, to, tl_, yl_ = y_oof, yb_oof, t_oof, t_lab, ytr_lab
            sm = None
            if a.dow_thin:
                sm = (select_alpha_schedule_matched(y_oof - yb_oof, k), held[1], held[2])
            preds, src, age, fits = predict_all(yb_te, yte, m_use, D, times_te, yo, ybo, to,
                                                yl_, tl_, float(z["prior"]), prior_age, held=held,
                                                schedmatch=sm)
            ev = sl.honest_eval_mask(m_use, D, n_te)
            score_sets = {"all": ev}
            if a.dow_thin:
                # the thinning table's convention: for k > 1 only the assays that did not return are scored
                score_sets["nonret"] = ev & (~m_use if k > 1 else np.ones(n_te, bool))
            res, cnt, sse, sy, syy = score(preds, yte, ev, age, blocks, n_blocks)
            # canonical check (non-thinned cells): must reproduce the cached canonical numbers
            if not a.dow_thin:
                d_a = abs(res["ema_adaptive"]["r2"] - float(z["canon_arrc_r2"]))
                d_p = abs(res["persistence"]["r2"] - float(z["canon_pers_r2"]))
                if max(d_a, d_p) > 1e-12:
                    print(f"[WARN] canonical mismatch {f}: {d_a:.2e} {d_p:.2e}", flush=True)
            rows = []
            for sset, evs in score_sets.items():
                if sset == "all":
                    res_s = res
                else:
                    res_s, cnt_s, sse_s, sy_s, syy_s = score(preds, yte, evs, age, blocks, n_blocks)
                    np.savez_compressed(os.path.join(out_npz_dir, f"{base}_{seed}_{param}_k{k}_p{ph}_{sset}.npz"),
                                        cnt=cnt_s.astype(np.int32), sse=sse_s.astype(np.float64),
                                        sy=sy_s, syy=syy_s, rules=np.array(RULES), edges=AGE_EDGES)
                fin = np.isfinite(age[evs])
                for name in RULES:
                    rows.append({"process": a.process, "base_model": base, "seed": seed, "param": param,
                                 "k": k, "phase": ph, "score_set": sset, "rule": name,
                                 "n_eval": int(evs.sum()), "n_returned": int(m_use.sum()),
                                 "mean_age_h": float(np.mean(age[evs][fin])) if fin.any() else float("nan"),
                                 **{m: round(v, 6) for m, v in res_s[name].items()}})
            for r in rows:
                r.update({kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in fits.items()})
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not header, index=False)
            header = True
            np.savez_compressed(os.path.join(out_npz_dir, f"{base}_{seed}_{param}_k{k}_p{ph}.npz"),
                                cnt=cnt.astype(np.int32), sse=sse.astype(np.float64),
                                sy=sy, syy=syy, rules=np.array(RULES), edges=AGE_EDGES)
            print(f"[ok] {tag} {base}/{seed}/{param} k={k} ph={ph} emaA={res['ema_adaptive']['r2']:.4f} "
                  f"pers={res['persistence']['r2']:.4f} kou={res['kalman_ou']['r2']:.4f}"
                  f"(hl={fits['kou_half_life_h']:.3g}h) mr={res['mr_persistence']['r2']:.4f} "
                  f"roll50={res['rolling_W50']['r2']:.4f} edec={res['ema_decay']['r2']:.4f}"
                  f"(hl={fits['edec_half_life_h']:.3g}h) ({time.time()-ct:.1f}s)", flush=True)
            if (time.time() - t0) / 60.0 > a.max_minutes:
                print("[stop] time budget reached; rerun to continue", flush=True)
                return 3
    print(f"[done] {tag} in {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", nargs="*", default=None)
    ap.add_argument("--dow-thin", action="store_true")
    ap.add_argument("--levels", nargs="*", type=float, default=None, help="FCC retention levels to evaluate")
    ap.add_argument("--max-minutes", type=float, default=110.0)
    a = ap.parse_args()
    if a.dow_thin and a.process != "dow":
        raise SystemExit("--dow-thin is for dow only")
    os.makedirs(a.out, exist_ok=True)
    return run_process(a)


if __name__ == "__main__":
    sys.exit(main())
