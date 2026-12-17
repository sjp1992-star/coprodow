#!/usr/bin/env python3
"""Summary of the alternative-reconstruction runs (seed 42, canonical cell): the input of Table
tab:supp_alternatives.

usage: alt_summary.py <alt_analysis_dir> <huber_alpha.csv> <pls_ncomp.csv>
reads  alt_summary_by_recon.csv, alt_by_base.csv (from analyze_runs.py alternatives)
writes alt_summary.csv (one row per reconstruction; no column in the units of the target) and
alt_numbers.md (a digest of the numbers).  Definitions:
  panel9  = 1 - mean MSE of the 9 classical bases / MSE of persistence (pooled MSE reduction)
  panel8  = the same without Huber
  tau10 / tau9 = Kendall tau of deployed R2 vs the canonical reconstruction (10 bases / without Huber)
  flip    = Huber (epsilon, alpha) or PLS n_components selected by the released rolling-origin CV
            differs from the canonical selection
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

D, HUB, PLS = sys.argv[1], sys.argv[2], sys.argv[3]
R = pd.read_csv(os.path.join(D, "alt_summary_by_recon.csv"))
pb = pd.read_csv(os.path.join(D, "alt_by_base.csv"))
B = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT", "KSF-Net"]
C9 = B[:9]
NOH = [b for b in B if b != "Huber"]
hub = pd.read_csv(HUB).set_index("recon")
pls = pd.read_csv(PLS).set_index("recon")
hub["sel"] = hub.tune.str.extract(r"(epsilon=\S+ alpha=\S+)")[0]
pls["sel"] = pls.tune.str.extract(r"(n_components=\d+)")[0]
can = R[R.recon == "canonical"].iloc[0]
rows = []
for _, r in R.iterrows():
    g = pb[pb.recon == r.recon].set_index("base_model")
    mse = g.arrc_rmse ** 2
    mp = float(g.persistence_rmse.iloc[0] ** 2)
    d10 = np.array([r[f"dep_{b}"] for b in B]); c10 = np.array([can[f"dep_{b}"] for b in B])
    d9 = np.array([r[f"dep_{b}"] for b in NOH]); c9 = np.array([can[f"dep_{b}"] for b in NOH])
    sk = {b: r[f"skill_{b}"] for b in B}
    rows.append(dict(
        recon=r.recon, fam=r.family, val_per_day=r.val_per_day, train_per_day=r.train_per_day,
        sg_med=r.scored_gap_median, sg_p25=r.scored_gap_p25, sg_p75=r.scored_gap_p75,
        sg_lt2=r.scored_frac_lt2h, sg_le1=r.scored_frac_le1h, n_eval=r.n_eval, pers=r.persistence_r2,
        tau10=kendalltau(d10, c10).correlation, tau9=kendalltau(d9, c9).correlation,
        maxd9=float(np.max(np.abs(d9 - c9))), best=r.best_deployed,
        n_beat10=int(sum(v > 0 for v in sk.values())),
        panel9=1 - mse[C9].mean() / mp, panel8=1 - mse[[b for b in C9 if b != "Huber"]].mean() / mp,
        skill_best=max(sk.values()), below=",".join(b for b in B if sk[b] <= 0),
        huber_sel=hub.sel.get(r.recon), pls_sel=pls.sel.get(r.recon),
        huber_static=hub.static_r2.get(r.recon), pls_static=pls.static_r2.get(r.recon),
        **{f"dep_{b}": r[f"dep_{b}"] for b in B}))
T = pd.DataFrame(rows)
T["flip"] = (T.huber_sel != hub.sel["canonical"]) | (T.pls_sel != pls.sel["canonical"])
T.to_csv(os.path.join(D, "alt_summary.csv"), index=False)

rnd = T[T.fam == "random"]
nf = rnd[~rnd.flip]
cr = T[T.recon == "canonical"].iloc[0]


def rng(s, f="{:.3f}"):
    return f"{f.format(s.min())}–{f.format(s.max())}"


L = ["# Alternative schedules (seed 42, canonical cell; canonical value in brackets)", ""]
L.append(f"random alternatives: {len(rnd)}; tuning flips: {int(rnd.flip.sum())} ({', '.join(rnd[rnd.flip].recon)})")
L.append(f"- validation assays per day {rng(rnd.val_per_day, '{:.2f}')} [{cr.val_per_day:.2f}]; "
         f"training {rng(rnd.train_per_day, '{:.2f}')} [{cr.train_per_day:.2f}]")
L.append(f"- scored feedback gap median {rng(rnd.sg_med, '{:.2f}')} h [{cr.sg_med:.2f}], "
         f"p25 {rng(rnd.sg_p25, '{:.2f}')} [{cr.sg_p25:.2f}], p75 {rng(rnd.sg_p75, '{:.2f}')} [{cr.sg_p75:.2f}], "
         f"share < 2 h {rng(100 * rnd.sg_lt2, '{:.1f}')}% [{100 * cr.sg_lt2:.1f}%]")
L.append(f"- scored assays {int(rnd.n_eval.min())}–{int(rnd.n_eval.max())} [{int(cr.n_eval)}]; "
         f"persistence R2 {rng(rnd.pers)} [{cr.pers:.3f}]")
L.append("- max |deployed R2 - canonical| per base, all 20 / the non-flip ones:")
for b in B:
    a = np.max(np.abs(rnd[f"dep_{b}"] - cr[f"dep_{b}"]))
    n = np.max(np.abs(nf[f"dep_{b}"] - cr[f"dep_{b}"]))
    L.append(f"  - {b}: {a:.3f} / {n:.3f}  (range all {rng(rnd[f'dep_{b}'])}; canonical {cr[f'dep_{b}']:.3f})")
L.append(f"- Kendall tau (10 bases): all {rng(rnd.tau10, '{:.2f}')}, median {rnd.tau10.median():.2f}; "
         f"non-flip {rng(nf.tau10, '{:.2f}')}, median {nf.tau10.median():.2f}")
L.append(f"- Kendall tau (9, no Huber): all {rng(rnd.tau9, '{:.2f}')}, median {rnd.tau9.median():.2f}")
L.append(f"- best deployed: {rnd.best.value_counts().to_dict()}")
L.append(f"- bases beating persistence: {rnd.n_beat10.value_counts().to_dict()} [canonical {cr.n_beat10}]; "
         f"below in flips: {sorted(set(rnd[rnd.flip].below))}")
L.append(f"- best MSE reduction vs persistence {rng(rnd.skill_best)} [{cr.skill_best:.3f}]")
L.append(f"- classical-9 pooled MSE reduction: non-flip {rng(nf.panel9)} [{cr.panel9:.3f}]; flips {rng(rnd[rnd.flip].panel9)}")
L.append(f"- classical-8 (no Huber): non-flip {rng(nf.panel8)}, flips {rng(rnd[rnd.flip].panel8)} [{cr.panel8:.3f}]")
L.append(f"- static R2 with the selection actually made: Huber flips {rng(rnd[rnd.flip].huber_static)}, "
         f"PLS flips {rng(rnd[rnd.flip].pls_static)}; canonical Huber {cr.huber_static:.3f}, PLS {cr.pls_static:.3f}")
L.append("")
L.append("## bounding cases")
for _, r in T[T.fam == "bound"].iterrows():
    L.append(f"- {r.recon}: val/day {r.val_per_day:.2f}, gap median {r.sg_med:.2f} h (<2 h {100 * r.sg_lt2:.0f}%), "
             f"n {int(r.n_eval)}, persistence {r.pers:.3f}, maxd9 {r.maxd9:.3f}, tau10 {r.tau10:.2f}, "
             f"best {r.best}, beat {r.n_beat10}/10, best skill {r.skill_best:.3f}, panel9 {r.panel9:.3f}, "
             f"flip {r.flip} (Huber {r.huber_sel}, PLS {r.pls_sel})")
open(os.path.join(D, "alt_numbers.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
