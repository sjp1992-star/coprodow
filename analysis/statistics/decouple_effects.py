#!/usr/bin/env python3
"""Decoupling effects with intervals (cells from decouple_cells.py).

For each retention p and classical base b (deployed R^2, ema_adaptive; static R^2 alongside):
  joint(p)  trained and deployed at p                   (canonical cell)
  X(p)      trained at 50%, deployed with feedback p    (feedback effect alone)
  Y(p)      trained at p, deployed with feedback 50%    (training effect alone)
Decomposition, exact because X(50) = joint(50):
  joint(p) - joint(50) = [X(p) - X(50)]  +  [joint(p) - X(p)]
                         feedback effect     training-density effect under sparse feedback
and the training-density effect under dense feedback is Y(p) - Y(50).
Intervals: the same circular block bootstrap of 144-record bins (L = 3 bins by default) for all
three sweeps, with masks kept fixed ("blk") or resampled ("two"); B = 20000.  The paper's table
uses --seeds 42 52 62 --tag _m3 (the three canonical masks).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap_lib as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="+", required=True, help="joint cells (fcc_*.npz)")
    ap.add_argument("--dcache", required=True, help="fccX_/fccY_ cells")
    ap.add_argument("--y", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", nargs="*", default=T.CLASSICAL9)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--rng", type=int, default=20261130)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="restrict to these masks (e.g. the three canonical masks 42 52 62)")
    a = ap.parse_args()
    y = np.load(a.y, allow_pickle=False).astype(float)
    bi, nb = T.fcc_bins(len(y))
    keys = ["static", "persistence", "ema_adaptive"]
    cj = T.load_cells(a.cache, "fcc", y, bi, nb, bases=a.bases, keys=keys, on_duplicate="keep_first")
    cx = T.load_cells([a.dcache], "fccX", y, bi, nb, bases=a.bases, keys=keys)
    cy = T.load_cells([a.dcache], "fccY", y, bi, nb, bases=a.bases, keys=keys)
    rets = sorted({k[2] for k in cx}, reverse=True)
    seeds = sorted(set.intersection(*[{k[1] for k in c} for c in (cj, cx, cy)]))
    if a.seeds:
        missing = [s for s in a.seeds if s not in seeds]
        if missing:
            sys.exit(f"masks {missing} are not in all three sweeps")
        seeds = sorted(a.seeds)
    bases = [b for b in a.bases if all((b, s, r) in c for c in (cj, cx, cy) for s in seeds for r in rets)]
    print(f"bases={bases} seeds={seeds} rets={rets}", flush=True)
    rng = np.random.default_rng(a.rng)
    C = T.cbb_counts(nb, a.L, a.B, rng)
    designs = {"point": (np.ones((1, nb)), np.ones((1, len(seeds)))),
               "blk": (C, T.replicate_weights(len(seeds), a.B, rng, "all")),
               "two": (C, T.replicate_weights(len(seeds), a.B, rng, "resample"))}

    def r2(cells, ret, d):
        P = T.Panel(cells, ret, bases, seeds=seeds)
        Cd, Wd = designs[d]
        s = T.summarize_effects(P, Cd, Wd)
        return s["r2_m"], s["r2_s"], s["r2_p"], s["mse_m"], s["mse_p"]

    def per_mask(cells, ret):
        P = T.Panel(cells, ret, bases, seeds=seeds)
        st = P.stats(np.ones((1, nb)))
        return st["r2_m"][0], st["r2_s"][0]          # (Nbase, M)

    res = {d: {} for d in designs}
    for d in designs:
        for r in rets:
            res[d][("J", r)] = r2(cj, r, d)
            res[d][("X", r)] = r2(cx, r, d)
            res[d][("Y", r)] = r2(cy, r, d)
    pm = {(sw, r): per_mask(c, r) for r in rets for sw, c in (("J", cj), ("X", cx), ("Y", cy))}
    # sanity: X(50) and Y(50) are the joint 50% cell
    for sw in ("X", "Y"):
        dmax = np.abs(res["point"][(sw, 50.0)][0] - res["point"][("J", 50.0)][0]).max()
        assert dmax < 1e-6, (sw, dmax)

    def quantities(R, r, agg):
        """agg: function (B, Nbase) -> (B, k)."""
        J, X, Y = R[("J", r)], R[("X", r)], R[("Y", r)]
        J50, X50, Y50 = R[("J", 50.0)], R[("X", 50.0)], R[("Y", 50.0)]
        q = {"dep_joint": agg(J[0]), "dep_X": agg(X[0]), "dep_Y": agg(Y[0]),
             "static_joint": agg(J[1]), "static_X": agg(X[1]), "pers_joint": J[2][:, None] * np.ones_like(agg(J[0])),
             "d_joint_vs_50": agg(J[0] - J50[0]),
             "d_feedback": agg(X[0] - X50[0]),
             "d_train_sparsefb": agg(J[0] - X[0]),
             "d_train_densefb": agg(Y[0] - Y50[0]),
             "d_static_train": agg(J[1] - J50[1]),
             "skill_X_vs_pers": agg(1 - X[3] / X[4][:, None]),
             "skill_joint_vs_pers": agg(1 - J[3] / J[4][:, None])}
        return q

    aggs = {"mean_classical": lambda A: A.mean(1, keepdims=True)}
    rows = []
    for r in rets:
        for label, agg in list(aggs.items()) + [("per_base", lambda A: A)]:
            qp = quantities(res["point"], r, agg)
            qb = quantities(res["blk"], r, agg)
            qt = quantities(res["two"], r, agg)
            names = ["mean" if label != "per_base" else b for b in (bases if label == "per_base" else [None])]
            for i, nm in enumerate(names):
                row = {"ret": r, "base": nm, "n_bases": len(bases) if label != "per_base" else 1,
                       "n_masks": len(seeds), "L_days": a.L, "B": a.B}
                for k in qp:
                    row[k] = qp[k][0, i]
                    if k.startswith("d_") or k.startswith("skill"):
                        row[f"{k}_lo_blk"], row[f"{k}_hi_blk"] = [float(v) for v in T.pct(qb[k][:, i])]
                        row[f"{k}_lo_two"], row[f"{k}_hi_two"] = [float(v) for v in T.pct(qt[k][:, i])]
                # mask-to-mask variation of the paired effects (masks fixed, full period)
                if label != "per_base":
                    JJ, XX, YY = pm[("J", r)][0].mean(0), pm[("X", r)][0].mean(0), pm[("Y", r)][0].mean(0)
                    J50 = pm[("J", 50.0)][0].mean(0)
                else:
                    JJ, XX, YY = pm[("J", r)][0][i], pm[("X", r)][0][i], pm[("Y", r)][0][i]
                    J50 = pm[("J", 50.0)][0][i]
                for k, v in {"d_train_sparsefb": JJ - XX, "d_train_densefb": YY - J50,
                             "d_feedback": XX - J50}.items():
                    row[f"{k}_mask_sd"] = float(np.std(v, ddof=1))
                    row[f"{k}_mask_min"], row[f"{k}_mask_max"] = float(v.min()), float(v.max())
                rows.append(row)
    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"decouple_effects_fcc{a.tag}.csv")
    out.to_csv(fn, index=False)
    with open(os.path.join(a.out, f"meta_decouple{a.tag}.json"), "w") as f:
        json.dump({"bases": bases, "seeds": seeds, "rets": rets, "L_days": a.L, "B": a.B, "rng": a.rng,
                   "cache": a.cache, "dcache": a.dcache}, f, indent=1)
    show = out[out.base == "mean"][["ret", "dep_joint", "dep_X", "dep_Y", "d_joint_vs_50", "d_feedback",
                                      "d_train_sparsefb", "d_train_sparsefb_lo_two", "d_train_sparsefb_hi_two",
                                      "d_train_densefb", "d_train_densefb_lo_two", "d_train_densefb_hi_two",
                                      "d_train_sparsefb_mask_sd"]]
    pd.set_option("display.width", 250)
    print(show.round(4).to_string(index=False))
    print("->", fn)


if __name__ == "__main__":
    main()
