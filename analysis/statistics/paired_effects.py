#!/usr/bin/env python3
"""Paired effects with time-block bootstrap intervals, per process and feedback density.

usage:
  paired_effects.py --process fcc --cache DIR [DIR ...] --y fcc_yte.npy --out OUTDIR
  paired_effects.py --process dow --cache DIR [DIR ...] --y dow_yte.npy --t dow_t_val.npy --out OUTDIR
Writes CSVs into OUTDIR (see README.md of this folder).  DIR holds the per-step prediction cells of
analysis/correctors/ext_classical.py and ext_deep.py.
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


def effect_table(panel, Cs, label_L, pred="ema_adaptive"):
    """Per-base effects vs persistence under several designs.
    Cs/Ws: dict design -> (C, W); 'point' must be present (C=1, W=1)."""
    res = {d: T.summarize_effects(panel, C, W, pred) for d, (C, W) in Cs.items()}
    pt = res["point"]
    rows = []
    # per-replicate effects on the full period (replicate-to-replicate variation)
    one = np.ones((1, panel.nb))
    st = panel.stats(one, pred)
    rep_skill = 1 - st["mse_m"][0] / st["mse_p"][0][None, :]      # (Nbase, M)
    rep_dr2 = st["r2_m"][0] - st["r2_p"][0][None, :]
    for i, b in enumerate(panel.bases):
        r = {"base": b, "family": T.FAMILY.get(b, "?"), "n_rep": panel.M, "L_bins": label_L,
             "r2_static": pt["r2_s"][0, i], "r2_model": pt["r2_m"][0, i], "r2_pers": pt["r2_p"][0],
             "dr2": pt["dr2"][0, i], "skill": pt["skill"][0, i],
             "skill_rep_sd": rep_skill[i].std(ddof=1) if panel.M > 1 else np.nan,
             "skill_rep_min": rep_skill[i].min(), "skill_rep_max": rep_skill[i].max(),
             "dr2_rep_sd": rep_dr2[i].std(ddof=1) if panel.M > 1 else np.nan,
             "n_rep_skill_pos": int((rep_skill[i] > 0).sum())}
        for d, o in res.items():
            if d == "point":
                continue
            lo, hi = T.pct(o["skill"][:, i]); r[f"skill_lo_{d}"], r[f"skill_hi_{d}"] = lo, hi
            lo, hi = T.pct(o["dr2"][:, i]); r[f"dr2_lo_{d}"], r[f"dr2_hi_{d}"] = lo, hi
            r[f"p_skill_le0_{d}"] = float((o["skill"][:, i] <= 0).mean())
        rows.append(r)
    return pd.DataFrame(rows), res


def pair_table(panel, res, pool, label_L):
    """Best vs second-best (fixed identities from the point estimate) within `pool`,
    each base vs the best, and best vs worst (band), all paired on the same replicates."""
    idx = [panel.bases.index(b) for b in pool if b in panel.bases]
    pt = res["point"]["r2_m"][0, idx]
    order = [idx[j] for j in np.argsort(-pt)]
    best, second, worst = order[0], order[1], order[-1]
    out = {"pool_n": len(idx), "best": panel.bases[best], "second": panel.bases[second],
           "worst": panel.bases[worst], "L_bins": label_L,
           "r2_best": res["point"]["r2_m"][0, best], "r2_second": res["point"]["r2_m"][0, second],
           "r2_worst": res["point"]["r2_m"][0, worst],
           "d_best_second": res["point"]["r2_m"][0, best] - res["point"]["r2_m"][0, second],
           "band": res["point"]["r2_m"][0, best] - res["point"]["r2_m"][0, worst]}
    one = np.ones((1, panel.nb))
    st = panel.stats(one)
    rep = st["r2_m"][0][best] - st["r2_m"][0][second]
    out["d_best_second_rep_sd"] = rep.std(ddof=1) if panel.M > 1 else np.nan
    out["n_rep_best_wins"] = int((rep > 0).sum())
    indist = {}
    for d, o in res.items():
        if d == "point":
            continue
        r2 = o["r2_m"]
        dd = r2[:, best] - r2[:, second]
        out[f"d_best_second_lo_{d}"], out[f"d_best_second_hi_{d}"] = T.pct(dd)
        out[f"p_best_second_le0_{d}"] = float((dd <= 0).mean())
        bw = r2[:, best] - r2[:, worst]
        out[f"band_lo_{d}"], out[f"band_hi_{d}"] = T.pct(bw)
        # re-selected band inside each replicate (range statistic, biased upward)
        rng_band = r2[:, idx].max(1) - r2[:, idx].min(1)
        out[f"band_resel_lo_{d}"], out[f"band_resel_hi_{d}"] = T.pct(rng_band)
        # set of bases whose interval vs the best includes 0
        s = []
        for j in idx:
            if j == best:
                continue
            lo, hi = T.pct(r2[:, best] - r2[:, j])
            if lo <= 0:
                s.append(panel.bases[j])
        indist[d] = s
        out[f"n_indist_from_best_{d}"] = len(s)
        out[f"indist_from_best_{d}"] = " ".join(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", choices=["fcc", "dow"], required=True)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--t", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--L", nargs="+", type=int, default=None, help="block lengths in bins; first is primary")
    ap.add_argument("--bases", nargs="+", default=None)
    ap.add_argument("--rets", nargs="+", type=float, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default=None, help="cell-file prefix if not the process name")
    ap.add_argument("--rng", type=int, default=20261128)
    ap.add_argument("--skill-def", choices=["ratio_of_means", "mean_of_ratios"], default="mean_of_ratios",
                    help="skill vs persistence: mean of per-mask ratios (the paper's definition, default) or ratio of mask-averaged MSEs")
    a = ap.parse_args()
    T.SKILL_DEF = a.skill_def
    os.makedirs(a.out, exist_ok=True)
    y = np.load(a.y, allow_pickle=False).astype(float)
    if a.process == "fcc":
        bin_idx, nb = T.fcc_bins(len(y))
        L_list = a.L or [3, 1, 7]
        bin_unit = "day"
    else:
        t = np.load(a.t, allow_pickle=False)
        bin_idx, nb = T.dow_bins(t)
        L_list = a.L or [1, 2, 4]
        bin_unit = "week"
    cells = T.load_cells(a.cache, a.prefix or a.process, y, bin_idx, nb, bases=a.bases, on_duplicate="keep_first")
    bases_all = sorted({k[0] for k in cells}, key=lambda b: (list(T.FAMILY).index(b) if b in T.FAMILY else 99))
    rets = a.rets or sorted({k[2] for k in cells}, reverse=True)
    # one random stream per retention level (seeded by the level), so that a level's intervals do not
    # depend on which other levels are in the same run; "msk" draws from its own stream.
    meta = {"process": a.process, "prefix": a.prefix or a.process, "n_bins": int(nb), "bin_unit": bin_unit, "B": a.B, "L_bins": L_list,
            "bases": bases_all, "rets": rets, "n_cells": len(cells), "rng_seed": a.rng, "rng_scheme": "default_rng([rng, round(ret*1000)]) per level; msk: [rng+1, ...]",
            "cache": [os.path.basename(os.path.normpath(c)) for c in a.cache]}
    meta["skill_def"] = a.skill_def
    eff_rows, pair_rows, sens_rows, sub_rows, panel_rows = [], [], [], [], []
    vsbest_rows, famgap_rows = [], []
    for ret in rets:
        rng = np.random.default_rng([a.rng, int(round(float(ret) * 1000))])
        rng_msk = np.random.default_rng([a.rng + 1, int(round(float(ret) * 1000))])
        panel = T.Panel(cells, ret, bases_all, seeds=a.seeds)
        M = panel.M
        L0 = L_list[0]
        C0 = T.cbb_counts(nb, L0, a.B, rng)
        designs = {"point": (np.ones((1, nb)), np.ones((1, M))),
                   "blk": (C0, T.replicate_weights(M, a.B, rng, "all")),       # period only
                   "two": (C0, T.replicate_weights(M, a.B, rng, "resample")),  # period + replicate
                   "one": (C0, T.replicate_weights(M, a.B, rng, "one"))}       # a single deployment
        if M == 1:
            designs.pop("two"); designs.pop("one")
        else:
            # masks/seeds only, test period fixed: the sampling error of the mask mean by itself
            designs["msk"] = (np.ones((a.B, nb)), T.replicate_weights(M, a.B, rng_msk, "resample"))
        et, res = effect_table(panel, designs, L0)
        et.insert(0, "ret", ret); et.insert(0, "process", a.process)
        eff_rows.append(et)
        classical = [b for b in T.CLASSICAL9 if b in panel.bases]
        pools = {"classical": classical, "classical+hybrid": classical + [b for b in T.HYBRID if b in panel.bases],
                 "all": panel.bases}
        for pname, pool in pools.items():
            if len(pool) >= 2:
                pr = pair_table(panel, res, pool, L0)
                pair_rows.append({"process": a.process, "ret": ret, "pool": pname, **pr})
        # each base vs the best classical base (fixed identity), and the classical-deep family gap
        cl_idx = [panel.bases.index(b) for b in classical]
        if cl_idx:
            best_i = cl_idx[int(np.argmax(res["point"]["r2_m"][0, cl_idx]))]
            for i, b in enumerate(panel.bases):
                if i == best_i:
                    continue
                vb = {"process": a.process, "ret": ret, "base": b, "family": T.FAMILY.get(b, "?"),
                      "best": panel.bases[best_i], "d_vs_best": res["point"]["r2_m"][0, i] - res["point"]["r2_m"][0, best_i]}
                for d, o in res.items():
                    if d == "point":
                        continue
                    vb[f"d_vs_best_lo_{d}"], vb[f"d_vs_best_hi_{d}"] = T.pct(o["r2_m"][:, i] - o["r2_m"][:, best_i])
                vsbest_rows.append(vb)
            deep_all = [panel.bases.index(b) for b in T.DEEP8 if b in panel.bases]
            valid = res["point"]["r2_s"][0] >= 0          # paper rule: degenerate static fit excluded
            for dset, deep_idx in [("all deep", deep_all), ("valid deep", [i for i in deep_all if valid[i]])]:
                if not deep_idx:
                    continue
                cl_v = [i for i in cl_idx if valid[i]]
                fg = {"process": a.process, "ret": ret, "deep_set": dset, "n_classical": len(cl_v), "n_deep": len(deep_idx),
                      "gap": res["point"]["r2_m"][0, cl_v].mean() - res["point"]["r2_m"][0, deep_idx].mean()}
                for d, o in res.items():
                    if d == "point":
                        continue
                    fg[f"gap_lo_{d}"], fg[f"gap_hi_{d}"] = T.pct(o["r2_m"][:, cl_v].mean(1) - o["r2_m"][:, deep_idx].mean(1))
                famgap_rows.append(fg)
        # panel (mean-MSE classical base) skill
        prow = {"process": a.process, "ret": ret, "n_classical": len(classical), "n_rep": M,
                "missing": " ".join(panel.missing)}
        if classical:
            ci = [panel.bases.index(b) for b in classical]
            sub = T.Panel(cells, ret, classical, seeds=a.seeds)
            r2 = {d: T.summarize_effects(sub, C, W) for d, (C, W) in designs.items()}
            prow.update({"r2_pers": r2["point"]["r2_p"][0], "r2_classical_mean": r2["point"]["r2_m"][0].mean(),
                         "panel_skill": r2["point"]["panel_skill"][0], "panel_dr2": r2["point"]["panel_dr2"][0]})
            one = np.ones((1, nb))
            st = sub.stats(one)
            rep_ps = 1 - st["mse_m"][0].mean(0) / st["mse_p"][0]
            prow["panel_skill_rep_sd"] = rep_ps.std(ddof=1) if M > 1 else np.nan
            prow["panel_skill_rep_min"], prow["panel_skill_rep_max"] = rep_ps.min(), rep_ps.max()
            for d in r2:
                if d == "point":
                    continue
                prow[f"panel_skill_lo_{d}"], prow[f"panel_skill_hi_{d}"] = T.pct(r2[d]["panel_skill"])
                prow[f"panel_dr2_lo_{d}"], prow[f"panel_dr2_hi_{d}"] = T.pct(r2[d]["panel_dr2"])
            nposet = et[et.base.isin(classical)]
            key = "two" if M > 1 else "blk"
            prow["n_classical_skill_ci_above0"] = int((nposet[f"skill_lo_{key}"] > 0).sum())
            prow["n_classical_skill_ci_below0"] = int((nposet[f"skill_hi_{key}"] < 0).sum())
        panel_rows.append(prow)
        # block-length sensitivity (two-stage where available)
        for L in L_list:
            C = T.cbb_counts(nb, L, a.B, rng)
            W = T.replicate_weights(M, a.B, rng, "resample" if M > 1 else "all")
            o = T.summarize_effects(panel, C, W)
            for i, b in enumerate(panel.bases):
                lo, hi = T.pct(o["skill"][:, i])
                sens_rows.append({"process": a.process, "ret": ret, "base": b, "L_bins": L,
                                  "design": "two" if M > 1 else "blk", "skill_lo": lo, "skill_hi": hi})
        # chronological sub-periods: 4 consecutive quarters of the test period
        q_edges = np.array_split(np.arange(nb), 4)
        for qi, qb in enumerate(q_edges, 1):
            qp = T.subset_panel(panel, qb)
            Lq = max(1, min(L0, len(qb) // 4))
            Cq = T.cbb_counts(len(qb), Lq, a.B, rng)
            Wq = T.replicate_weights(M, a.B, rng, "resample" if M > 1 else "all")
            oq = T.summarize_effects(qp, Cq, Wq)
            pq = T.summarize_effects(qp, np.ones((1, len(qb))), np.ones((1, M)))
            for i, b in enumerate(panel.bases):
                lo, hi = T.pct(oq["skill"][:, i])
                sub_rows.append({"process": a.process, "ret": ret, "quarter": qi, "bins": f"{qb[0]}-{qb[-1]}",
                                 "base": b, "skill": pq["skill"][0, i], "skill_lo": lo, "skill_hi": hi,
                                 "dr2": pq["dr2"][0, i], "r2_pers": pq["r2_p"][0]})
        print(f"[{a.process} ret={ret:g}] bases={len(panel.bases)} reps={M} missing={panel.missing}", flush=True)
    tag = f"_{a.tag}" if a.tag else ""
    pd.concat(eff_rows).to_csv(os.path.join(a.out, f"effects_vs_persistence_{a.process}{tag}.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, f"best_vs_second_{a.process}{tag}.csv"), index=False)
    pd.DataFrame(panel_rows).to_csv(os.path.join(a.out, f"panel_skill_{a.process}{tag}.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(os.path.join(a.out, f"block_sensitivity_{a.process}{tag}.csv"), index=False)
    pd.DataFrame(sub_rows).to_csv(os.path.join(a.out, f"subperiods_{a.process}{tag}.csv"), index=False)
    pd.DataFrame(vsbest_rows).to_csv(os.path.join(a.out, f"vs_best_{a.process}{tag}.csv"), index=False)
    if famgap_rows:
        pd.DataFrame(famgap_rows).to_csv(os.path.join(a.out, f"family_gap_{a.process}{tag}.csv"), index=False)
    with open(os.path.join(a.out, f"meta_{a.process}{tag}.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
