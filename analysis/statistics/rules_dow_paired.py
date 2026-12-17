#!/usr/bin/env python3
"""Correction rules on one Dow base (default HistGBDT), all 628 scored assays, with paired intervals.

For every rule r in the per-step predictions of analysis/correctors/ext_classical.py (static base, persistence,
naive, decreasing gain 1/(n+1) = qin_obl, constant-gain OBL K = 0.83 and 0.74), the paired effect
    training-calibrated EMA minus r      in deployed R^2 (and in the MSE reduction relative to persistence)
with the interval method of paired_effects.py: circular block bootstrap over one-week calendar bins (35 bins),
block one week (sensitivity two and four weeks), B = 20000, percentile 95 %.  Seeds are resampled in the
two-stage design ("two"); "blk" keeps all seeds; "one" draws a single seed.

The random stream and the order of draws copy paired_effects.py for Dow (default_rng([20261128, 1000]):
block counts first, then the seed weights, then the block-length sensitivity draws), so the
training-calibrated-EMA-minus-persistence interval here is identical to the one in effects_vs_persistence_dow.csv.
Also written: the paired intervals of the decreasing gain and of the static base minus persistence.

usage: rules_dow_paired.py --cache DIR --y dow_yte.npy --t dow_t_val.npy --out OUTDIR [--base HistGBDT]
Writes OUTDIR/rules_dow_<base>.csv (its rmse column is in the units of the data), rules_dow_<base>_vs_persistence.csv
and rules_dow_<base>_meta.json.  make_statistics_tables.py turns the first into the supplementary rule table.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap_lib as T  # noqa: E402

REF = "ema_adaptive"
RULES = ["obl_constK_0.74", "obl_constK_0.83", "naive", "persistence", "qin_obl", "static"]
LABEL = {"ema_adaptive": "Training-calibrated EMA", "obl_constK_0.74": "OBL, constant K=0.74",
         "obl_constK_0.83": "OBL, constant K=0.83", "naive": "Naive (last residual)",
         "persistence": "Persistence (no model)", "qin_obl": "Decreasing K=1/(n+1)", "static": "Static base"}
KEYS = [REF] + RULES


def bin_sums(y, preds, bin_idx, nb, keep):
    """Per-bin n, sum y, sum y^2 and SSE per predictor over the steps in `keep`."""
    bi, ye = bin_idx[keep], y[keep]
    out = {"n": np.bincount(bi, minlength=nb).astype(float),
           "sy": np.bincount(bi, weights=ye, minlength=nb),
           "syy": np.bincount(bi, weights=ye * ye, minlength=nb), "sse": {}}
    for k, p in preds.items():
        e = ye - p[keep]
        out["sse"][k] = np.bincount(bi, weights=e * e, minlength=nb)
    return out


def resampled(S, C, W):
    """S: list over seeds of bin sums.  C: (B, nb) bin counts, W: (B, M) seed weights (rows sum to M).
    Returns seed-weighted R^2 and MSE per predictor, each (B,)."""
    M = len(S)
    w = W / M
    r2 = {k: np.zeros(C.shape[0]) for k in KEYS}
    mse = {k: np.zeros(C.shape[0]) for k in KEYS}
    for j, s in enumerate(S):
        n = C @ s["n"]
        sst = C @ s["syy"] - (C @ s["sy"]) ** 2 / n
        for k in KEYS:
            sse = C @ s["sse"][k]
            r2[k] += w[:, j] * (1 - sse / sst)
            mse[k] += w[:, j] * (sse / n)
    return r2, mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--t", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="HistGBDT")
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--L", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--rng", type=int, default=20261128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    y = np.load(a.y, allow_pickle=False).astype(float)
    t = np.load(a.t, allow_pickle=False)
    bin_idx, nb = T.dow_bins(t)
    files = sorted(glob.glob(os.path.join(a.cache, f"dow_{a.base}_*_1.npz")))
    if not files:
        sys.exit(f"no cells for {a.base} in {a.cache}")
    seeds, P, ev0, prior = [], [], None, []
    for f in files:
        _, base, seed, ret = T.parse_name(f)
        z = np.load(f, allow_pickle=False)
        ev = z["eval_mask"].astype(bool)
        if ev0 is None:
            ev0 = ev
        if not np.array_equal(ev, ev0):
            sys.exit(f"eval mask differs across seeds: {f}")
        P.append({k: z[k].astype(float) for k in KEYS})
        prior.append(float(z["prior"]))
        seeds.append(seed)
    n_eval = int(ev0.sum())
    same = all(np.array_equal(P[0][k], p[k]) for p in P[1:] for k in KEYS)
    first = int(np.flatnonzero(ev0)[0])
    pers_first_is_prior = bool(np.isclose(P[0]["persistence"][first], prior[0]))
    keep628 = ev0.copy()
    S628 = [bin_sums(y, p, bin_idx, nb, keep628) for p in P]
    M = len(P)

    # --- same stream and draw order as paired_effects.py (Dow, ret = 1.0) ---
    rng = np.random.default_rng([a.rng, 1000])
    L0 = a.L[0]
    C0 = T.cbb_counts(nb, L0, a.B, rng)
    W_all = T.replicate_weights(M, a.B, rng, "all")
    W_two = T.replicate_weights(M, a.B, rng, "resample") if M > 1 else W_all
    W_one = T.replicate_weights(M, a.B, rng, "one") if M > 1 else W_all
    sens = []
    for L in a.L:
        sens.append((L, T.cbb_counts(nb, L, a.B, rng), T.replicate_weights(M, a.B, rng, "resample" if M > 1 else "all")))

    rows, extra = [], []
    for basis, S in [("628", S628)]:
        pt_r2, pt_mse = resampled(S, np.ones((1, nb)), np.ones((1, M)))
        designs = {"blk": (C0, W_all), "two": (C0, W_two), "one": (C0, W_one)}
        res = {d: resampled(S, C, W) for d, (C, W) in designs.items()}
        res_sens = {L: resampled(S, C, W) for L, C, W in sens}
        n = int(sum(s["n"].sum() for s in S[:1]))
        for k in KEYS:
            r = {"basis": basis, "n_eval": n, "base": a.base, "rule": k, "label": LABEL[k],
                 "r2": pt_r2[k][0], "rmse": float(np.sqrt(pt_mse[k][0])),
                 "mse_red_vs_pers_pct": 100 * (1 - pt_mse[k][0] / pt_mse["persistence"][0])}
            if k != REF:
                r["d_r2"] = pt_r2[REF][0] - pt_r2[k][0]
                r["d_msered_pp"] = 100 * (pt_mse[k][0] - pt_mse[REF][0]) / pt_mse["persistence"][0]
                for d, (r2b, mseb) in res.items():
                    dd = r2b[REF] - r2b[k]
                    r[f"d_r2_lo_{d}"], r[f"d_r2_hi_{d}"] = T.pct(dd)
                    r[f"p_d_r2_le0_{d}"] = float((dd <= 0).mean())
                    ds = 100 * (mseb[k] - mseb[REF]) / mseb["persistence"]
                    r[f"d_msered_lo_{d}"], r[f"d_msered_hi_{d}"] = T.pct(ds)
                for L, (r2b, _) in res_sens.items():
                    r[f"d_r2_lo_L{L}"], r[f"d_r2_hi_L{L}"] = T.pct(r2b[REF] - r2b[k])
            rows.append(r)
        # Section 4.4: decreasing gain against persistence (and static against persistence)
        for k in ["qin_obl", "static"]:
            e = {"basis": basis, "n_eval": n, "base": a.base, "contrast": f"{k} - persistence",
                 "d_r2": pt_r2[k][0] - pt_r2["persistence"][0]}
            for d, (r2b, _) in res.items():
                e[f"d_r2_lo_{d}"], e[f"d_r2_hi_{d}"] = T.pct(r2b[k] - r2b["persistence"])
            extra.append(e)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"rules_dow_{a.base}.csv"), index=False)
    pd.DataFrame(extra).to_csv(os.path.join(a.out, f"rules_dow_{a.base}_vs_persistence.csv"), index=False)
    meta = {"base": a.base, "seeds": seeds, "seeds_identical_predictions": bool(same), "n_eval_628": n_eval,
            "first_eval_index": first, "persistence_first_assay_equals_training_prior": pers_first_is_prior,
            "n_bins": int(nb), "bin_unit": "week", "B": a.B, "L_bins": a.L, "rng": [a.rng, 1000],
            "rng_note": "same stream and draw order as paired_effects.py for Dow, so EMA - persistence matches its table",
            "files": [os.path.basename(f) for f in files]}
    with open(os.path.join(a.out, f"rules_dow_{a.base}_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
