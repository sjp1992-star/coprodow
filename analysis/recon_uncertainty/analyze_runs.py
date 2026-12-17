#!/usr/bin/env python3
"""Summaries of the runs: (1) suspect-handling variants, (2) alternative reconstructions.

usage:
  analyze_runs.py suspects <results.csv> <outdir>
  analyze_runs.py alternatives <results.csv> <alternatives_meta.csv> <outdir> [--canon-3seed <results.csv>]

Every metric is the canonical cell (regular schedule, L=1, D=1).  'deployed' = the
training-calibrated EMA corrector (mode ema_adaptive), 'static' = base model alone.
The outputs hold RMSE and MAE in the units of the target (and alt_summary_by_recon.csv the value columns of
alternatives_meta.csv): keep them local; public_tables.py writes the shipped copies without them.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # mdtable
from mdtable import to_md  # noqa: E402
from scipy.stats import kendalltau

MODE = "ema_adaptive"
BASES = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
         "XGBoost", "HistGBDT", "KSF-Net"]
METRICS = ["base_test_r2", "arrc_r2", "persistence_r2", "skill_vs_pers", "base_skill_vs_pers",
           "arrc_rmse", "persistence_rmse", "arrc_mae", "persistence_mae", "base_mae", "n_eval"]


def per_base(df, by):
    """Mean over seeds for each (by..., base); adds the MAE analogue of the skill score."""
    d = df[df["mode"] == MODE]
    out = d.groupby(by + ["base_model"])[METRICS].mean().reset_index()
    out["mae_skill_vs_pers"] = 1.0 - out["arrc_mae"] / out["persistence_mae"]
    return out


def ranking(sub, col):
    s = sub.set_index("base_model")[col].reindex(BASES)
    return s


def tau(a, b):
    ok = a.notna() & b.notna()
    if ok.sum() < 3:
        return np.nan
    return float(kendalltau(a[ok], b[ok]).correlation)


def fmt_table(df, floatfmt=3):
    return to_md(df, f".{floatfmt}f")


def suspects(res_csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(res_csv)
    pb = per_base(df, ["variant"])
    pb.to_csv(os.path.join(outdir, "suspects_by_base.csv"), index=False)
    head = pb[pb.variant == "headline"].set_index("base_model")
    rows = []
    for v, g in pb.groupby("variant"):
        g = g.set_index("base_model").reindex(BASES)
        dep, sta = g["arrc_r2"], g["base_test_r2"]
        rows.append(dict(
            variant=v, n_eval=int(g.n_eval.iloc[0]),
            persistence_r2=g.persistence_r2.iloc[0], persistence_mae=g.persistence_mae.iloc[0],
            best_deployed=dep.idxmax(), best_deployed_r2=dep.max(),
            second_deployed=dep.drop(dep.idxmax()).idxmax(), second_deployed_r2=dep.drop(dep.idxmax()).max(),
            n_beat_persistence=int((g.skill_vs_pers > 0).sum()),
            n_beat_persistence_mae=int((g.mae_skill_vs_pers > 0).sum()),
            skill_range=f"{g.skill_vs_pers.min():.3f}..{g.skill_vs_pers.max():.3f}",
            mae_skill_range=f"{g.mae_skill_vs_pers.min():.3f}..{g.mae_skill_vs_pers.max():.3f}",
            best_static=sta.idxmax(), best_static_r2=sta.max(),
            tau_deployed_vs_headline=tau(dep, head.reindex(BASES)["arrc_r2"]),
            tau_static_vs_headline=tau(sta, head.reindex(BASES)["base_test_r2"]),
            tau_mae_vs_headline=tau(-g["arrc_mae"], -head.reindex(BASES)["arrc_mae"]),
            best_mae=g["arrc_mae"].idxmin(), best_mae_value=g["arrc_mae"].min(),
            mean_deployed_r2=dep.mean(), mean_deployed_mae=g["arrc_mae"].mean(),
        ))
    S = pd.DataFrame(rows)
    order = {"headline": 0, "retain": 1, "scored_not_fed": 2, "fed_not_scored": 3}
    S = S.sort_values("variant", key=lambda s: s.map(order))
    S.to_csv(os.path.join(outdir, "suspects_summary_by_variant.csv"), index=False)
    # wide table: deployed R2 / MAE per base and variant
    wide = pb.pivot(index="base_model", columns="variant", values=["arrc_r2", "arrc_mae", "base_test_r2", "skill_vs_pers",
                                                                   "mae_skill_vs_pers"])
    wide = wide.reindex(BASES)
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    wide.reset_index().to_csv(os.path.join(outdir, "suspects_wide.csv"), index=False)
    with open(os.path.join(outdir, "suspects_tables.md"), "w") as f:
        f.write("## Suspect-handling variants (canonical cell, mean over seeds)\n\n")
        f.write(fmt_table(S, 4) + "\n\n")
        for met in ("arrc_r2", "arrc_mae", "base_test_r2", "skill_vs_pers", "mae_skill_vs_pers"):
            cols = [c for c in wide.columns if c.startswith(met + "|")]
            t = wide[cols].copy()
            t.columns = [c.split("|")[1] for c in cols]
            t = t[[c for c in ["headline", "retain", "scored_not_fed", "fed_not_scored"] if c in t.columns]]
            f.write(f"### {met}\n\n" + to_md(t.reset_index(), ".4f") + "\n\n")
    print(S.T.to_string())


def alternatives(res_csv, meta_csv, outdir, canon3=None):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(res_csv)
    meta = pd.read_csv(meta_csv)
    pb = per_base(df, ["recon"])
    pb.to_csv(os.path.join(outdir, "alt_by_base.csv"), index=False)
    can = pb[pb.recon == "canonical"].set_index("base_model").reindex(BASES)
    rows = []
    for rname, g in pb.groupby("recon"):
        g = g.set_index("base_model").reindex(BASES)
        dep, sta = g["arrc_r2"], g["base_test_r2"]
        r = dict(recon=rname, n_eval=int(g.n_eval.iloc[0]) if g.n_eval.notna().any() else np.nan,
                 n_bases=int(dep.notna().sum()),
                 persistence_r2=g.persistence_r2.dropna().iloc[0] if g.persistence_r2.notna().any() else np.nan,
                 persistence_mae=g.persistence_mae.dropna().iloc[0] if g.persistence_mae.notna().any() else np.nan,
                 best_deployed=dep.idxmax(), best_deployed_r2=dep.max(),
                 margin_best_second=dep.max() - dep.drop(dep.idxmax()).max(),
                 n_beat_persistence=int((g.skill_vs_pers > 0).sum()),
                 best_skill=g.skill_vs_pers.max(),
                 best_static=sta.idxmax(), best_static_r2=sta.max(),
                 tau_deployed=tau(dep, can["arrc_r2"]), tau_static=tau(sta, can["base_test_r2"]),
                 tau_mae=tau(-g["arrc_mae"], -can["arrc_mae"]),
                 tau_skill=tau(g["skill_vs_pers"], can["skill_vs_pers"]))
        for b in BASES:
            r[f"dep_{b}"] = dep[b]
            r[f"skill_{b}"] = g.skill_vs_pers[b]
            r[f"mae_{b}"] = g.arrc_mae[b]
            r[f"static_{b}"] = sta[b]
        rows.append(r)
    R = pd.DataFrame(rows).merge(meta, left_on="recon", right_on="name", how="left")
    # gaps between consecutive scored validation assays = what the corrector actually sees
    pdir = os.path.join(os.path.dirname(res_csv), "preds")
    sg = []
    for rname in R.recon:
        f = os.path.join(pdir, f"{rname}__headline__Ridge__42.npz")
        if not os.path.exists(f):
            sg.append(dict(recon=rname)); continue
        z = np.load(f)
        ts = np.sort(z["t"][z["eval_mask"].astype(bool)])
        g = np.diff(ts)
        sg.append(dict(recon=rname, scored_gap_median=float(np.median(g)), scored_gap_mean=float(g.mean()),
                       scored_gap_p25=float(np.percentile(g, 25)), scored_gap_p75=float(np.percentile(g, 75)),
                       scored_gap_max=float(g.max()), scored_frac_lt2h=float(np.mean(g < 2)),
                       scored_frac_le1h=float(np.mean(g <= 1.0 + 1e-9)), scored_n=int(len(ts))))
    R = R.merge(pd.DataFrame(sg), on="recon", how="left")
    R.to_csv(os.path.join(outdir, "alt_summary_by_recon.csv"), index=False)
    rnd = R[R.family == "random"]
    # spread across the random family, per base, vs canonical
    sp = []
    for b in BASES:
        for met, pre in (("deployed R2", "dep_"), ("skill vs persistence", "skill_"), ("deployed MAE", "mae_"),
                         ("static R2", "static_")):
            x = rnd[pre + b]
            c = float(R.loc[R.recon == "canonical", pre + b].iloc[0])
            sp.append(dict(base=b, metric=met, canonical=c, alt_min=x.min(), alt_median=x.median(), alt_max=x.max(),
                           alt_sd=x.std(ddof=1), max_abs_diff=float(np.max(np.abs(x - c)))))
    SP = pd.DataFrame(sp)
    if canon3 is not None:
        c3 = pd.read_csv(canon3)
        c3 = c3[(c3["mode"] == MODE) & (c3["variant"] == "headline")]
        sd = c3.groupby("base_model")[["arrc_r2", "skill_vs_pers", "arrc_mae", "base_test_r2"]].agg(lambda s: s.max() - s.min())
        rngmap = {"deployed R2": "arrc_r2", "skill vs persistence": "skill_vs_pers", "deployed MAE": "arrc_mae",
                  "static R2": "base_test_r2"}
        SP["seed_range_canonical"] = [float(sd.loc[b, rngmap[m]]) if b in sd.index else np.nan
                                      for b, m in zip(SP.base, SP.metric)]
    SP.to_csv(os.path.join(outdir, "alt_spread_by_base.csv"), index=False)
    keep = ["recon", "family", "train_per_day", "val_per_day", "val_gap_med", "val_gap_p25", "val_gap_p75",
            "val_frac_lt2h", "scored_gap_median", "scored_gap_mean", "scored_gap_max", "scored_frac_lt2h",
            "train_joint_slack", "val_joint_slack", "n_eval", "persistence_r2", "best_deployed",
            "best_deployed_r2", "margin_best_second", "n_beat_persistence", "tau_deployed", "tau_static", "tau_mae"]
    keep = [k for k in keep if k in R.columns]
    with open(os.path.join(outdir, "alt_tables.md"), "w") as f:
        f.write("## Alternative reconstructions (canonical cell)\n\n")
        f.write(to_md(R[keep], ".3f") + "\n\n")
        f.write("## Random family (n=%d): summary\n\n" % len(rnd))
        summ = rnd[[k for k in keep if k not in ("recon", "family", "best_deployed")]].describe().T[["mean", "min", "50%", "max"]]
        f.write(to_md(summ, ".3f", index=True) + "\n\n")
        f.write("best deployed model counts: " + str(rnd.best_deployed.value_counts().to_dict()) + "\n\n")
        f.write("## Per-base spread across the random family vs canonical\n\n")
        f.write(to_md(SP, ".4f") + "\n")
    print(R[keep].to_string())
    print(SP[SP.metric == "deployed R2"].to_string())


if __name__ == "__main__":
    if sys.argv[1] == "suspects":
        suspects(sys.argv[2], sys.argv[3])
    else:
        c3 = None
        if "--canon-3seed" in sys.argv:
            c3 = sys.argv[sys.argv.index("--canon-3seed") + 1]
        alternatives(sys.argv[2], sys.argv[3], sys.argv[4], c3)
