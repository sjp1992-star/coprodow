#!/usr/bin/env python3
"""The tables of the section "Uncertainty of the reconstructed assay schedule" of the Supplementary Material, and
the numbers that the main text (Section 3.4) and the Supplementary Material quote from these runs.

Reads the scale-free summaries of public_tables.py (default: tables/ next to this script) and writes
  table_supp_recon_synthetic.tex      Table tab:supp_recon_synthetic (synthetic recovery check)
  table_supp_alternatives.tex         Table tab:supp_alternatives (alternative reconstructions)
  table_supp_suspects.tex             Table tab:supp_suspects (30 July assay excluded or retained)
  text_values.csv                     every number the text quotes from these files, as printed, with its definition
The printed suspect table also has the deployed MAE, which is in the units of the target and is not in tables/:
without --suspects-full the table has the R^2 columns only; with --suspects-full <suspects_by_base.csv of a rerun
(analyze_runs.py suspects)> it is the printed table.  Every check that fails stops the script before writing.

usage: make_recon_tables.py [--tables DIR] [--out DIR] [--suspects-full CSV]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tables", default=os.path.join(HERE, "tables"))
ap.add_argument("--out", required=True)
ap.add_argument("--suspects-full", default=None)
a = ap.parse_args()
TB = lambda f: pd.read_csv(os.path.join(a.tables, f))  # noqa: E731
BASES = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT",
         "KSF-Net"]
NAME = {"RandomForest": "Random forest"}                 # row label as in Table 1
FAILED = []


def need(ok, what):
    if not ok:
        FAILED.append(what)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


# ================================================================ synthetic recovery check
s = TB("synthetic_reps.csv")
s = s[(s.tol_mult == 1.0) & (s.collapse == True)]  # noqa: E712
rows = []
for (scn, sp), g in s.groupby(["scenario", "split"], sort=False):
    rows.append(" & ".join([
        scn if sp == "train" else "", "train" if sp == "train" else "val.",
        f"{pct(g.recall.mean())} ({pct(g.recall.min())}--{pct(g.recall.max())})",
        f"{pct(g.precision.mean())} ({pct(g.precision.min())}--{pct(g.precision.max())})",
        pct(g.frac_dt_lt1min.mean()), f"{g.dt_p99_min.mean():.0f}", pct(g.x_row_agree.mean()),
        pct(g.frac_close_flag.mean()), pct(g.iso_frac_dt_lt1min.mean())]) + r" \\")
HDR = [r"\begin{tabular}[b]{@{}c@{}}" + h + r"\end{tabular}" for h in
       ["Recall\\\\(\\%)", "Precision\\\\(\\%)", "Error $<$1\\\\min (\\%)", "p99 error\\\\(min)",
        "Same input\\\\hour (\\%)", "Close\\\\pairs (\\%)", "Isolated,\\\\$<$1 min (\\%)"]]
SYN = [r"\begin{table}[htbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
       r"\caption{Synthetic recovery check: schedules interpolated, rounded and stored like the released Dow column, "
       r"then recovered with the same algorithm. S1: the recovered schedule with every time redrawn within its "
       r"feasible range; S2: independent gaps from the recovered gap distribution with values from a random walk "
       r"quantised to the laboratory reporting grid; S2s: as S2 with 30\% of consecutive assays repeating the "
       r"previous value; S3: as S1 with 5\% additional re-assays one to two hours later. Mean over 20 replicates "
       r"(range in parentheses). Time error and input hour refer to matched assays; close pairs are assays less "
       r"than 2~h from a neighbour.}",
       r"\label{tab:supp_recon_synthetic}",
       r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
       r"Design & Split & " + " & ".join(HDR) + r" \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}",
                                                                      r"\end{table}"]

# ================================================================ alternative reconstructions
T = TB("alt_summary.csv").set_index("recon")
can = T.loc["canonical"]


def maxd(r, bases):
    return float(np.max([abs(r[f"dep_{b}"] - can[f"dep_{b}"]) for b in bases]))


def other_bases(r):  # bases other than KSF-Net; Huber and PLS only where their CV selection is unchanged
    return [b for b in BASES if b != "KSF-Net" and (not r.flip or b not in ("Huber", "PLS"))]


rnd = T[T.fam == "random"]
cols = [("canonical",), None, ("hidden_dense",), ("timing_lo", "timing_hi"), ("tol2", "tol3"), ("split_all",)]
head = ["Canonical", "20 random\\\\(range)", "Densest\\\\hidden", "Earliest /\\\\latest",
        "Bounds\\\\$\\times$2 / $\\times$3", "Straddles\\\\split"]
head = [r"\begin{tabular}[b]{@{}c@{}}" + h + r"\end{tabular}" for h in head]


def cell(fmt, f, upper=False):
    out = []
    for c in cols:
        if c is None:
            v = [f(r) for _, r in rnd.iterrows()]
            out.append(fmt(max(v)) if upper else f"{fmt(min(v))}--{fmt(max(v))}")
        else:
            out.append(" / ".join(fmt(f(T.loc[n])) for n in c))
    return out


f2, f3, f0 = (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}"), (lambda x: f"{x:.0f}")
f1 = lambda x: f"{x:.1f}"  # noqa: E731
arows = [
    ("Validation assays per day", cell(f2, lambda r: r.val_per_day)),
    ("Scored validation assays", cell(f0, lambda r: r.n_eval)),
    ("Median gap between scored assays (h)", cell(f2, lambda r: r.sg_med)),
    ("Scored gaps shorter than 2 h (\\%)", cell(f1, lambda r: 100 * r.sg_lt2)),
    ("Persistence $R^2$", cell(f3, lambda r: r.pers)),
    ("Huber and PLS hyperparameters as canonical", None),
    ("Largest $|\\Delta R^2|$, KSF-Net", cell(f3, lambda r: maxd(r, ["KSF-Net"]), upper=True)),
    ("Largest $|\\Delta R^2|$, other bases$^a$", cell(f3, lambda r: maxd(r, other_bases(r)), upper=True)),
    ("Kendall $\\tau$ of the ranking$^b$", cell(f2, lambda r: r.tau10)),
    ("Bases with lower MSE than persistence$^c$", None),
    ("Best MSE reduction vs persistence (\\%)", cell(f1, lambda r: 100 * r.skill_best)),
]
hp, nb = [], []
for c in cols:
    if c is None:
        hp.append(f"{int((~rnd.flip).sum())} of {len(rnd)}")
        vc = rnd.n_beat10.value_counts().sort_index(ascending=False)
        nb.append(", ".join(f"{k} ({v})" for k, v in vc.items()))
    else:
        hp.append(" / ".join("no" if T.loc[n].flip else "yes" for n in c))
        nb.append(" / ".join(str(int(T.loc[n].n_beat10)) for n in c))
arows[5] = (arows[5][0], hp)
arows[9] = (arows[9][0], nb)
for i, (lab, v) in enumerate(arows):
    if lab.startswith("Largest") or lab.startswith("Kendall"):
        arows[i] = (lab, ["--"] + v[1:])
nf = rnd[~rnd.flip]
tau_nf = f"{nf.tau10.min():.2f}--{nf.tau10.max():.2f}"
ALT = [r"\begin{table}[htbp]", r"\centering\footnotesize",
       r"\caption{Alternative reconstructions of the Dow assay schedule. Canonical cell (regular schedule, "
       r"$L = 1$, $D = 1$, training-calibrated EMA), seed 42 for every schedule; $\Delta R^2$ is the change in "
       r"deployed $R^2$ against the canonical schedule. The random column gives the range over the twenty "
       r"alternatives.}",
       r"\label{tab:supp_alternatives}",
       r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X" + "c" * len(head) + "@{}}",
       r"\toprule", " & " + " & ".join(head) + r" \\", r"\midrule"]
ALT += [f"{lab} & " + " & ".join(v) + r" \\" for lab, v in arows]
ALT += [r"\bottomrule", r"\end{tabularx}",
        r"\par\smallskip\raggedright $^a$ Huber and PLS only where their cross-validated hyperparameters are "
        r"unchanged. $^b$ Ten bases, against the canonical ranking; " + tau_nf +
        r" in the schedules where the hyperparameters are unchanged. $^c$ Of ten; in the random column, "
        r"the number of schedules in brackets.",
        r"\end{table}"]

# ================================================================ suspect assay excluded / retained
pb = TB("suspects_by_base.csv")
h = pb[pb.variant == "headline"].set_index("base_model").reindex(BASES)
r = pb[pb.variant == "retain"].set_index("base_model").reindex(BASES)
need(not h.arrc_r2.isna().any() and not r.arrc_r2.isna().any(), "suspects: a base is missing")
full = None
if a.suspects_full:
    f_ = pd.read_csv(a.suspects_full)
    full = {v: f_[f_.variant == v].set_index("base_model").reindex(BASES) for v in ("headline", "retain")}
    for v, g in (("headline", h), ("retain", r)):           # the full file must be the run behind tables/
        need(np.allclose(full[v].arrc_r2.to_numpy(float), g.arrc_r2.to_numpy(float), rtol=0, atol=1e-12),
             f"--suspects-full: deployed R2 ({v}) differs from tables/suspects_by_base.csv")
tr2 = kendalltau(h.arrc_r2, r.arrc_r2).correlation
tmae = kendalltau(h.mae_rank, r.mae_rank).correlation      # ranks of the deployed MAE (tables/ has no MAE)
mae_cols = full is not None
body = [" & ".join(["Persistence", f"{h.persistence_r2.iloc[0]:.3f}", f"{r.persistence_r2.iloc[0]:.3f}"]
                   + ([f"{full['headline'].persistence_mae.iloc[0]:.3f}", f"{full['retain'].persistence_mae.iloc[0]:.3f}"]
                      if mae_cols else [])) + r" \\", r"\midrule"]
for b in BASES:
    body.append(" & ".join([NAME.get(b, b), f"{h.loc[b, 'arrc_r2']:.3f}", f"{r.loc[b, 'arrc_r2']:.3f}"]
                           + ([f"{full['headline'].loc[b, 'arrc_mae']:.3f}", f"{full['retain'].loc[b, 'arrc_mae']:.3f}"]
                              if mae_cols else [])) + r" \\")
if mae_cols:
    need(abs(kendalltau(full["headline"].arrc_mae, full["retain"].arrc_mae).correlation - tmae) < 1e-12,
         "--suspects-full: Kendall tau of the MAE differs from the one of the ranks in tables/")
body += [r"\midrule",
         f"Kendall $\\tau$ of the ranking & \\multicolumn{{2}}{{c}}{{{tr2:.2f}}}"
         + (f" & \\multicolumn{{2}}{{c}}{{{tmae:.2f}}}" if mae_cols else "") + r" \\",
         f"Bases with lower MSE than persistence & {int((h.skill_vs_pers > 0).sum())}/10 & "
         f"{int((r.skill_vs_pers > 0).sum())}/10" + (" & &" if mae_cols else "") + r" \\"]
SUS = [r"\begin{table}[t]", r"\centering\small",
       r"\caption{Canonical Dow cell with the 30 July 2017 suspect assay excluded (as in the main text, 628 scored assays) "
       r"or retained (629). Deployed accuracy of the training-calibrated EMA, mean over seeds. The 12 July "
       r"suspect value is never scored (missing input).}",
       r"\label{tab:supp_suspects}"]
if mae_cols:
    SUS += [r"\begin{tabular}{lrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Deployed $R^2$} & \multicolumn{2}{c}{Deployed MAE} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r" & Excluded & Retained & Excluded & Retained \\"]
else:
    SUS += [r"\begin{tabular}{lrr}", r"\toprule", r" & \multicolumn{2}{c}{Deployed $R^2$} \\",
            r"\cmidrule(lr){2-3}", r" & Excluded & Retained \\"]
SUS += [r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
need(int(h.n_eval.iloc[0]) == 628 and int(r.n_eval.iloc[0]) == 629, "suspects: scored assays are not 628 / 629")

# ================================================================ numbers quoted in the text
V = []          # key, printed (verbatim in the manuscript or supplement), value, definition
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
        10: "ten", 20: "twenty"}
ORD = {1: "first", 2: "second", 3: "third", 9: "ninth"}


def add(key, printed, value, definition):
    V.append(dict(key=key, printed=printed, value=value, definition=definition))


def rngp(lo, hi, f):           # a range of percentages as printed: $lo$--$hi\%$
    return f"${f(lo)}$--${f(hi)}\\%$"


r0 = lambda x: f"{x:.0f}"   # noqa: E731
r1 = lambda x: f"{x:.1f}"   # noqa: E731
r1c = lambda x: "100" if abs(x - 100) < 1e-9 else f"{x:.1f}"   # noqa: E731  (100 % printed without decimals)
r2 = lambda x: f"{x:.2f}"   # noqa: E731
r3 = lambda x: f"{x:.3f}"   # noqa: E731
up = lambda x, nd: np.ceil(x * 10 ** nd - 1e-9) / 10 ** nd   # noqa: E731  (an upper bound, rounded up)

# ---- synthetic recovery check (means over the 20 replicates of each design and split, as in the table)
gm = s.groupby(["scenario", "split"]).agg(recall=("recall", "mean"), precision=("precision", "mean"),
                                         lt1=("frac_dt_lt1min", "mean"), iso=("iso_frac_dt_lt1min", "mean"),
                                         n=("rep", "size"))
need(set(gm.n) == {20} and len(gm) == 8, "synthetic: not 20 replicates for each of 4 designs x 2 splits")
add("synthetic_reps", r"Four synthetic designs, each replicated $20$ times on both splits", 20,
    "replicates per design and split (synthetic_reps.csv, rounding bounds x1, straddles collapsed)")
nos = gm.drop(index="S2s", level=0)
add("synthetic_recall", f"the recovery finds {rngp(100 * nos.recall.min(), 100 * nos.recall.max(), r0)} of the assays",
    f"{100 * nos.recall.min():.2f}..{100 * nos.recall.max():.2f}",
    "mean recall per design and split, range over S1, S2, S3 and both splits (%)")
add("synthetic_isolated_1min", f"essentially exactly ({rngp(100 * gm.iso.min(), 100 * gm.iso.max(), r1)} within "
    "one minute)", f"{100 * gm.iso.min():.2f}..{100 * gm.iso.max():.2f}",
    "mean share of isolated matched assays (no recovered neighbour within 2 h) with |time error| < 1 min (%)")
cov = s.dropna(subset=["interval_coverage"])
cg = cov.groupby(["scenario", "split"]).interval_coverage.agg(["size", "mean", "min"])
need(set(cg["size"]) == {3} and len(cg) == 8, "synthetic: interval coverage not computed on 3 replicates each")
# The Supplementary Material does not quote the coverage of the feasible intervals, so it is not a
# text value; the check above is kept.

# ---- alternative reconstructions (seed 42)
meta = TB("alternatives_meta.csv").set_index("name")
mr = meta[meta.family == "random"]
need(len(rnd) == 20 and len(mr) == 20, "alternatives: not twenty random schedules")
add("alt_count", r"twenty alternatives are drawn from the set consistent with it", len(rnd),
    "random alternative schedules (alt_summary.csv, fam == random)")
mv = lambda c: f"${int(mr[c].min())}$--${int(mr[c].max())}$"   # noqa: E731
add("alt_moved_added", f"Each alternative moves {mv('train_n_moved')} training and {mv('val_n_moved')} validation "
    f"assays and adds {mv('train_n_hidden')} hidden training and {mv('val_n_hidden')} hidden validation assays",
    ";".join(f"{int(mr[c].min())}..{int(mr[c].max())}" for c in ("train_n_moved", "val_n_moved", "train_n_hidden",
                                                                  "val_n_hidden")),
    "per random schedule: assays moved within their feasible intervals and hidden assays added (training, validation)")
c3 = h.arrc_r2                       # three-seed means of the canonical cell (suspect excluded) from the same runs
d42 = max(abs(can[f"dep_{b}"] - c3[b]) for b in BASES)
add("alt_seed42_vs_mean", r"on the canonical schedule this run differs from the three-seed means of the main text "
    f"by at most ${up(d42, 3):.3f}$ in deployed $R^{{2}}$", f"{d42:.4f}",
    "largest |deployed R2 of the canonical schedule, seed 42 - mean over seeds 42, 52, 62| over the ten bases "
    "(an upper bound, rounded up)")
fl = rnd[rnd.flip]
need(len(fl) == 2, "alternatives: the cross-validated hyperparameters do not change on exactly two schedules")
add("alt_flip_count_supp", f"In the other {WORD[len(fl)]} alternatives Huber and PLS", len(fl),
    "random schedules on which the cross-validated Huber or PLS hyperparameters differ from the canonical ones")
gap_dev = float((rnd.sg_med - can.sg_med).abs().max())
need(gap_dev <= 0.1, "alternatives: median scored gap moves by more than 0.1 h")
d_oth = max(maxd(rr, other_bases(rr)) for _, rr in nf.iterrows())
d_ksf = max(maxd(rr, ["KSF-Net"]) for _, rr in nf.iterrows())
add("alt_within", f"within ${up(d_oth, 2):.2f}$ of its canonical value, except KSF-Net, which stays within "
    f"${up(d_ksf, 2):.2f}$",
    f"{d_oth:.4f};{d_ksf:.4f}", "largest |change in deployed R2| on the random schedules with unchanged "
    "hyperparameters, bases other than KSF-Net; KSF-Net (upper bounds, rounded up)")
hsel = {n: T.loc[n, "huber_sel"] for n in ["canonical"] + list(fl.index)}
psel = {n: T.loc[n, "pls_sel"] for n in ["canonical"] + list(fl.index)}
alpha = lambda x: float(x.split("alpha=")[1])   # noqa: E731
need(all(alpha(hsel["canonical"]) / alpha(hsel[n]) == 100 for n in fl.index), "Huber penalty not 100x weaker")
need(psel["canonical"] == "n_components=3" and all(psel[n] == "n_components=5" for n in fl.index),
     "PLS components not 3 -> 5")
add("alt_flip_settings", "favours a hundredfold weaker Huber penalty and five instead of three PLS components",
    "; ".join(f"{n}: {hsel[n]}, {psel[n]}" for n in hsel), "selected hyperparameters (canonical, then the two schedules)")
add("alt_flip_huber", f"(deployed $R^{{2}}$ from ${fl.dep_Huber.min():.1f}$ to ${fl.dep_Huber.max():.1f}$)",
    f"{fl.dep_Huber.min():.4f}..{fl.dep_Huber.max():.4f}", "deployed R2 of Huber on the two schedules")
pls_loss = can.dep_PLS - fl.dep_PLS
need(set(np.round(pls_loss, 2)) == {0.06}, "PLS loss is not about 0.06 on both schedules")
add("alt_flip_pls", "PLS loses about $0.06$", f"{pls_loss.min():.4f}..{pls_loss.max():.4f}",
    "canonical deployed R2 of PLS minus that on each of the two schedules")
need(set(fl.n_beat10) == {7}, "not seven of ten bases more accurate than persistence on both schedules")
add("alt_flip_beat", "seven of ten bases are more accurate than persistence", "7;7", "bases with lower MSE than persistence (of ten)")
add("alt_flip_tau", f"falls to ${fl.tau10.min():.2f}$--${fl.tau10.max():.2f}$",
    f"{fl.tau10.min():.4f}..{fl.tau10.max():.4f}", "Kendall tau of the deployed R2 of the ten bases, against canonical")
fh = TB("fixed_hyper.csv")
fx = fh[(fh.recon.isin(fl.index)) & fh.canonical_setting.astype(bool)]
need(set(fx.model) == {"Huber", "PLS"} and len(fx) == 2 * len(fl), "fixed_hyper: rows of the canonical settings")
dmax = float(fx.diff_vs_canonical_same_setting.abs().max())
add("alt_fixed_hyper", f"stays within ${up(dmax, 3):.3f}$ of its canonical value", f"{dmax:.4f}",
    "largest |static R2 on the schedule - static R2 on the canonical schedule| with the canonical hyperparameters, "
    "Huber and PLS on the two schedules (an upper bound, rounded up)")
fc = fh[fh.recon == "canonical"]
worse = all(g[~g.canonical_setting.astype(bool)].static_r2.max() < float(g[g.canonical_setting.astype(bool)].static_r2.iloc[0])
            for _, g in fc.groupby("model"))
need(worse, "the settings selected on the two schedules are not worse on the canonical schedule")
add("alt_settings_worse_on_canonical", "the settings selected on them are also worse on the canonical schedule",
    "; ".join(f"{rr.model} {rr.setting}: {rr.static_r2:.3f}" for rr in fc.itertuples()),
    "static R2 on the canonical schedule with each setting (canonical setting first)")
hd = T.loc["hidden_dense"]
add("dense_hidden_gap", f"shortens from ${can.sg_med:.1f}$ to ${hd.sg_med:.1f}$~h", f"{can.sg_med:.3f};{hd.sg_med:.3f}",
    "median gap between scored assays, canonical and densest hidden-assay schedule (h)")
add("dense_hidden_margin", f"narrows from ${100 * can.skill_best:.1f}\\%$ to ${100 * hd.skill_best:.1f}\\%$",
    f"{100 * can.skill_best:.2f};{100 * hd.skill_best:.2f}",
    "MSE reduction of the best base against persistence (%), canonical and densest hidden-assay schedule")
dp = hd.pers - can.pers
dm = float(np.mean([hd[f"dep_{b}"] - can[f"dep_{b}"] for b in BASES]))
need(dp > dm, "persistence does not gain more than the corrected bases on average")
add("dense_hidden_persistence_gain", "persistence gains slightly more than the corrected bases do on average",
    f"{dp:.4f};{dm:.4f}", "change in R2 on the densest hidden-assay schedule: persistence; mean of the ten bases")
add("tolerance_val_count", f"moves the recovered validation count only from ${int(meta.loc['canonical', 'val_n'])}$ "
    f"to ${int(meta.loc['tol3', 'val_n'])}$", f"{int(meta.loc['canonical', 'val_n'])};{int(meta.loc['tol3', 'val_n'])}",
    "recovered validation assays at the exact rounding bounds and at three times them")

# ---- rounding ties
tc = TB("tie_counts.csv").set_index("split")
ts = TB("tie_summary.csv")
need(int(tc.loc["train", "only_canonical"]) == 0 and int(tc.loc["train", "only_tie"]) == 0,
     "ties: the training schedule changes")
dt = float(ts.d_deployed_r2.abs().max())
add("ties_replaced", f"replaces ${int(tc.loc['val', 'only_canonical'])}$ of the $\\PaperNumDowValAssays$ validation "
    f"assays by ${int(tc.loc['val', 'only_tie'])}$ others (${int(tc.loc['val', 'scored_tie'])}$ scored assays "
    "instead of $\\PaperNumDowValModelAssays$)",
    f"{int(tc.loc['val', 'only_canonical'])};{int(tc.loc['val', 'only_tie'])};{int(tc.loc['val', 'scored_tie'])}",
    "validation assays only in the canonical schedule; only with the tolerance headroom; scored assays then")
need(int(tc.loc["val", "assays_canonical"]) == 756 and int(tc.loc["val", "scored_canonical"]) == 628,
     "ties: the canonical counts are not 756 / 628")
add("ties_r2", f"changes no deployed $R^{{2}}$ of the canonical cell (seed 42) by more than ${up(dt, 4):.4f}$",
    f"{dt:.6f}", "largest |change in deployed R2| over the ten bases (an upper bound, rounded up)")

# ---- the suspect assays
ev = TB("suspects_evidence.csv")
E = {(q, t_): v for q, t_, v in zip(ev.quantity, ev.timestamp.fillna(""), ev.value)}
J12, J30 = "2017-07-12 08:00:00", "2017-07-30 20:00:00"
rtm = {d: E[("ratio_to_train_max", t_)] for d, t_ in (("12", J12), ("30", J30))}
rnb = {d: E[("ratio_to_neighbours", t_)] for d, t_ in (("12", J12), ("30", J30))}
w = lambda x: WORD[int(round(x))]   # noqa: E731
add("suspect_ratios_ms", f"roughly {w(rtm['30'])} and {w(rtm['12'])} times the training maximum and "
    f"{w(rnb['30'])} and {w(rnb['12'])} times the mean of their neighbours",
    f"{rtm['30']:.3f};{rtm['12']:.3f};{rnb['30']:.3f};{rnb['12']:.3f}",
    "suspect value / largest recovered training assay; / mean of the two neighbouring assays (30 July, 12 July)")
add("suspect_ratios_supp", f"the two values are {w(rtm['12'])} and {w(rtm['30'])} times the largest training assay "
    f"and {w(rnb['12'])} and {w(rnb['30'])} times the mean of their neighbours",
    f"{rtm['12']:.3f};{rtm['30']:.3f};{rnb['12']:.3f};{rnb['30']:.3f}", "as suspect_ratios_ms (12 July, 30 July)")
need(all(E[("next_gap_h", t_)] == 1.0 for t_ in (J12, J30)), "suspects: the next assay is not one hour later")
add("suspect_next_hour", "Each is followed one hour later by a normal-range value",
    f"{E[('next_gap_h', J12)]:.3f};{E[('next_gap_h', J30)]:.3f}", "gap to the next recovered assay (h)")
need(E[("lag_features_complete", J12)] == 0 and E[("lag_features_complete", J30)] == 1,
     "suspects: lag features not incomplete on 12 July and complete on 30 July")
add("suspect_12jul_unscored", "cannot be scored under any treatment", "0;1",
    "lag features complete at the suspect hour (12 July, 30 July)")
zo = {d: E[("max_abs_z_excl_x39", t_)] for d, t_ in (("12", J12), ("30", J30))}
pc = {d: int(E[("validation_percentile_of_max_abs_z_excl_x39", t_)]) for d, t_ in (("12", J12), ("30", J30))}
th = lambda n: f"{n}th"   # noqa: E731
add("suspect_z_other", f"the largest $|z|$ of the other inputs, ${zo['12']:.1f}$ and ${zo['30']:.1f}$, is at the "
    f"{th(pc['12'])} and {th(pc['30'])} percentiles", f"{zo['12']};{zo['30']};{pc['12']};{pc['30']}",
    "largest |z| over the inputs except x39 at the suspect hour; its percentile over the validation hours")
x39 = E[("x39_share_z_above_3_validation", "")]
need(8.5 <= E[("x39_z_median_validation", "")] < 9.5, "x39 is not shifted by about nine standard deviations")
add("suspect_x39", f"in ${100 * x39:.0f}\\%$ of them", f"{x39:.2f}",
    "share of validation hours with x39 more than three training standard deviations above its training mean")
dd = h.arrc_r2 - r.arrc_r2
ds = h.base_test_r2 - r.base_test_r2
add("spike_deployed_drop", f"\\newcommand{{\\PaperNumDowSpikeInclDeployedDropMin}}{{{dd.min():.2f}}}",
    f"{dd.min():.4f}..{dd.max():.4f}", "deployed R2 excluded - retained, smallest over the ten bases (macro)")
add("spike_deployed_drop_max", f"\\newcommand{{\\PaperNumDowSpikeInclDeployedDropMax}}{{{dd.max():.2f}}}",
    f"{dd.max():.4f}", "deployed R2 excluded - retained, largest over the ten bases (macro)")
add("spike_static_drop", f"\\newcommand{{\\PaperNumDowSpikeInclStaticDropMin}}{{{ds.min():.2f}}}",
    f"{ds.min():.4f}..{ds.max():.4f}", "static R2 excluded - retained, smallest over the ten bases (macro)")
add("spike_static_drop_max", f"\\newcommand{{\\PaperNumDowSpikeInclStaticDropMax}}{{{ds.max():.2f}}}",
    f"{ds.max():.4f}", "static R2 excluded - retained, largest over the ten bases (macro)")
pdrop = float(h.persistence_r2.iloc[0] - r.persistence_r2.iloc[0])
need(pdrop > dd.max(), "persistence does not lose more than every corrected base")
add("spike_persistence_drop_ms", f"that of persistence by ${pdrop:.2f}$", f"{pdrop:.4f}",
    "persistence R2 excluded - retained")
add("spike_persistence_drop_supp", f"loses more (${pdrop:.2f}$) than any corrected base", f"{pdrop:.4f}",
    "as spike_persistence_drop_ms; larger than every base's drop")
nbh, nbr = int((h.skill_vs_pers > 0).sum()), int((r.skill_vs_pers > 0).sum())
need(nbr == 10 and nbh == 9, "suspects: not 9/10 (excluded) and 10/10 (retained) bases beat persistence")
add("spike_beat_ms", "all ten corrected bases then have a lower mean squared error than persistence", f"{nbh};{nbr}",
    "bases with lower MSE than persistence (of ten), excluded; retained")
add("spike_beat_supp", "against nine of ten with it excluded", f"{nbh};{nbr}", "as spike_beat_ms")
disc = sum(1 for i in range(10) for j in range(i + 1, 10)
           if (h.mae_rank.iloc[i] - h.mae_rank.iloc[j]) * (r.mae_rank.iloc[i] - r.mae_rank.iloc[j]) < 0)
need(disc == 1, "the MAE ranking changes by more than one swap")
add("spike_mae_tau_supp", f"unchanged but for one swap ($\\tau={tmae:.2f}$)", f"{tmae:.4f};{disc}",
    "Kendall tau of the deployed MAE of the ten bases, excluded vs retained; discordant pairs")
add("spike_r2_tau_ms", f"changes the $R^{{2}}$ ranking (Kendall $\\tau={tr2:.2f}$)", f"{tr2:.4f}",
    "Kendall tau of the deployed R2 of the ten bases, excluded vs retained")
rk_h = h.arrc_r2.rank(ascending=False)
rk_r = r.arrc_r2.rank(ascending=False)
need(rk_r.idxmin() == "ExtraTrees", "ExtraTrees is not first with the value retained")
need(r.ema_alpha_mean.idxmax() == "KSF-Net", "KSF-Net's calibrated gain is not the largest")
add("spike_rank_change", f"(Kendall $\\tau={tr2:.2f}$: ExtraTrees moves to first, and KSF-Net, whose calibrated "
    f"feedback gain is the largest, falls from {ORD[int(rk_h['KSF-Net'])]} to {ORD[int(rk_r['KSF-Net'])]})",
    f"{tr2:.4f};{int(rk_h['KSF-Net'])};{int(rk_r['KSF-Net'])};{r.ema_alpha_mean['KSF-Net']:.3f}",
    "tau; KSF-Net's rank by deployed R2 excluded, retained; its calibrated gain (mean over seeds, retained)")
add("spike_scored", f"adds exactly one scored assay ($\\PaperNumDowValModelAssays$ to ${int(r.n_eval.iloc[0])}$)",
    f"{int(h.n_eval.iloc[0])};{int(r.n_eval.iloc[0])}", "scored assays, excluded; retained")

if FAILED:
    raise SystemExit("checks failed, nothing written:\n  " + "\n  ".join(FAILED))
os.makedirs(a.out, exist_ok=True)
for name, lines in (("table_supp_recon_synthetic.tex", SYN), ("table_supp_alternatives.tex", ALT),
                    ("table_supp_suspects.tex", SUS)):
    open(os.path.join(a.out, name), "w").write("\n".join(lines) + "\n")
pd.DataFrame(V).to_csv(os.path.join(a.out, "text_values.csv"), index=False)
print(f"3 tables and {len(V)} text values written to {a.out}"
      + ("" if mae_cols else " (suspect table without the MAE columns)"))
