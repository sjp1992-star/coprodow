#!/usr/bin/env python3
"""The tables and text values of the paired comparisons, from the result CSVs in tables/.

usage (from the package root):
  python analysis/statistics/make_statistics_tables.py [--tables analysis/statistics/tables] --out DIR

Reads the outputs of paired_effects.py (Dow and FCC), rules_dow_paired.py, fs_effects.py, fs_cell_level.py,
decouple_effects.py (--tag _m3), bands.py and interval_marks.py, all in one folder, and writes
  table_paired_effects.tex       paired effects against persistence and between bases, (A) whole test period and
                                 (B) four consecutive test periods (tab:paired_effects)
  table_supp_dow_paired.tex      Dow, every base against persistence (tab:supp_dow_paired)
  table_fs_per_process.tex       variable selection per process, Dow and FCC at 10, 2 and 1% (tab:fs_per_process,
                                 main text)
  table_supp_fs_per_process.tex  the same at every retention level, with intervals (tab:supp_fs_per_process)
  table_supp_dow_rules.tex       Dow correction rules on HistGBDT (tab:supp_dow_rules)
  table_supp_decouple.tex        training-label density against feedback density, three canonical masks
                                 (tab:supp_decouple)
  text_values.csv                every number the text quotes from these files, as printed, with its full-precision
                                 value and its definition; the script stops if a statement of the text no longer
                                 holds (for example, which intervals exclude zero)
The tabulars are those of the paper; captions may differ in wording.  The RMSE column of the Dow rule table is in
the units of the data and is written only when the rules CSV has its rmse column (a run of rules_dow_paired.py
on the data); the shipped CSV does not.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np
import pandas as pd

GAP_H = {50.0: 0.3, 30.0: 0.6, 20.0: 0.8, 10.0: 1.7, 5.0: 3.3, 3.0: 5.6, 2.0: 8.5, 1.0: 17.0}
SHORT = {"Ridge": "Ridge", "ElasticNet": "EN", "Lasso": "Lasso", "Huber": "Huber", "PLS": "PLS",
         "RandomForest": "RF", "ExtraTrees": "ET", "XGBoost": "XGB", "HistGBDT": "HGB", "KSF-Net": "KSF"}
NAME = {"RandomForest": "Random forest"}
CL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
LEVELS = [50.0, 30.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0]
MAIN_FCC = [10.0, 2.0, 1.0]   # FCC retention levels of the main-text selection table (every level in the supplement)


def f3(x):
    return "---" if pd.isna(x) else f"{x:.3f}".replace("-", "$-$")


def fsgn(x, d=3):
    if pd.isna(x):
        return "---"
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$")


def skill_def_of(d, *metas):
    """Skill definition recorded by paired_effects.py --skill-def in the meta files (absent: ratio_of_means).
    Every meta file given must exist and agree."""
    defs = set()
    for m in metas:
        f = os.path.join(d, m)
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        defs.add(json.load(open(f)).get("skill_def", "ratio_of_means"))
    if len(defs) != 1:
        raise ValueError(f"skill definitions differ in {metas}: {defs}")
    return defs.pop()


def pc(x, d=0):
    """Percent. With d=0: one decimal when the magnitude is below 1.95, otherwise an integer (0.14 prints as 0.1,
    -0.04 as -0.0)."""
    if pd.isna(x):
        return "---"
    v = 100 * x
    if d == 0 and abs(v) < 1.95:
        d = 1
    return f"{v:.{d}f}".replace("-", "$-$")


def ci_pc(lo, hi, d=0):
    return f"[{pc(lo, d)}, {pc(hi, d)}]"


def ci3(lo, hi, d=3):
    return f"[{fsgn(lo, d)}, {fsgn(hi, d)}]"


def tabular(text):
    """The tabular of a table file (what the paper prints, without the caption)."""
    i0 = text.index("\\begin{tabular")
    end = "\\end{tabular*}" if text[i0:].startswith("\\begin{tabular*}") else "\\end{tabular}"
    return text[i0:text.index(end, i0) + len(end)]


# ---------------------------------------------------------------- paired effects, (A) whole period and (B) sub-periods
def panel_a(res, d_key="two"):
    ps_f = pd.read_csv(os.path.join(res, "panel_skill_fcc.csv"))
    ps_d = pd.read_csv(os.path.join(res, "panel_skill_dow.csv"))
    bs_f = pd.read_csv(os.path.join(res, "best_vs_second_fcc.csv"))
    bs_d = pd.read_csv(os.path.join(res, "best_vs_second_dow.csv"))
    bs_f = bs_f[bs_f.pool == "classical"]; bs_d = bs_d[bs_d.pool == "classical"]
    lines = []
    for _, r in ps_f.sort_values("ret", ascending=False).iterrows():
        b = bs_f[bs_f.ret == r.ret].iloc[0]
        lines.append(
            f"FCC {r.ret:g}\\% & {GAP_H[r.ret]:.1f} & {f3(r.r2_pers)} & {f3(r.r2_classical_mean)} & "
            f"{pc(r.panel_skill)} {ci_pc(r[f'panel_skill_lo_{d_key}'], r[f'panel_skill_hi_{d_key}'])} & "
            f"{int(r.n_classical_skill_ci_above0)}/{int(r.n_classical_skill_ci_below0)} & "
            f"{SHORT[b.best]}$-${SHORT[b.second]} {fsgn(b.d_best_second)} {ci3(b[f'd_best_second_lo_{d_key}'], b[f'd_best_second_hi_{d_key}'])} & "
            f"{fsgn(b.band)} {ci3(b[f'band_lo_{d_key}'], b[f'band_hi_{d_key}'])} \\\\")
    r = ps_d.iloc[0]; b = bs_d.iloc[0]
    dk = "two" if f"panel_skill_lo_two" in ps_d.columns and not pd.isna(r.get("panel_skill_lo_two", np.nan)) else "blk"
    lines.append("\\midrule")
    lines.append(
        f"Dow & 9.5 & {f3(r.r2_pers)} & {f3(r.r2_classical_mean)} & "
        f"{pc(r.panel_skill)} {ci_pc(r[f'panel_skill_lo_{dk}'], r[f'panel_skill_hi_{dk}'])} & "
        f"{int(r.n_classical_skill_ci_above0)}/{int(r.n_classical_skill_ci_below0)} & "
        f"{SHORT[b.best]}$-${SHORT[b.second]} {fsgn(b.d_best_second)} {ci3(b[f'd_best_second_lo_{dk}'], b[f'd_best_second_hi_{dk}'])} & "
        f"{fsgn(b.band)} {ci3(b[f'band_lo_{dk}'], b[f'band_hi_{dk}'])} \\\\")
    return (r"""\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l c c c c c l c@{}}
    \toprule
    & Gap & \multicolumn{2}{c}{Deployed $R^{2}$} & MSE red.\ vs & Bases & Best $-$ second & Best $-$ worst \\
    \cmidrule(lr){3-4}
    Setting & (h) & Persistence & Classical mean & persistence (\%) & $>$/$<$ & $\Delta R^{2}$ & $\Delta R^{2}$ \\
    \midrule
""" + "\n".join("    " + l for l in lines) + r"""
    \bottomrule
  \end{tabular*}""")


def panel_b(res):
    """Four consecutive test periods: range of the MSE reduction over the nine classical bases (%) and the number of
    bases whose interval lies above / below zero."""
    sub = {"fcc": pd.read_csv(os.path.join(res, "subperiods_fcc.csv")),
           "dow": pd.read_csv(os.path.join(res, "subperiods_dow.csv"))}
    pcs = lambda v: (f"{v:.1f}" if abs(v) < 1.95 else f"{v:.0f}").replace("-", "$-$")
    rows = []
    for lab, proc, lev in [(f"FCC {l:g}\\%", "fcc", l) for l in LEVELS] + [("Dow", "dow", None)]:
        s = sub[proc]
        cells = []
        for q in (1, 2, 3, 4):
            g = s[s.base.isin(CL) & (s.quarter == q) & (True if lev is None else s.ret == lev)]
            if len(g) != 9:
                raise SystemExit(f"sub-periods {lab} period {q}: {len(g)} classical bases")
            v = 100 * g.skill
            cells.append(f"{pcs(v.min())} to {pcs(v.max())} ({int((g.skill_lo > 0).sum())}/{int((g.skill_hi < 0).sum())})")
        rows.append(f"    {lab} & " + " & ".join(cells) + r" \\")
    rows.insert(8, r"    \midrule")
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l cccc@{}}\n    \\toprule\n"
            "    Setting & Period 1 & Period 2 & Period 3 & Period 4 \\\\\n    \\midrule\n" + "\n".join(rows) +
            "\n    \\bottomrule\n  \\end{tabular*}")


INTERRUPT_CASES = ["original", "gap_le_24h_excl_pre", "gap_le_6h_excl_pre", "gap_le_1h_excl_pre", "continuous"]


def panel_c(res):
    """FCC without the predictions made across a recording interruption (fcc_interruptions.csv is the
    output of analysis/fcc_interruptions/interruptions.py, which needs the time stamps of the FCC records and the
    per-step predictions): MSE reduction (%), 95% interval and mean number of scored steps per mask."""
    t = pd.read_csv(os.path.join(res, "fcc_interruptions.csv")).set_index(["ret", "case"])
    rows = []
    for lev in LEVELS:
        cells = []
        for case in INTERRUPT_CASES:
            r = t.loc[(int(lev), case)]
            cells.append(f"{pc(r.skill_pct / 100)} {ci_pc(r.lo / 100, r.hi / 100)} ({r.mean_n:,.0f})")
        rows.append(f"    FCC {lev:g}\\% & " + " & ".join(cells) + r" \\")
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l ccccc@{}}\n    \\toprule\n"
            "    & & \\multicolumn{3}{c}{Without predictions across an interruption longer than} & No interruption \\\\\n"
            "    \\cmidrule(lr){3-5}\n"
            "    Setting & All scored steps & 24~h & 6~h & 1~h & since the label \\\\\n    \\midrule\n" +
            "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular*}")


def paired_effects_table(res, out):
    # FCC: the paper's MSE reduction is the mean of the per-mask ratios.  On Dow persistence is one series for every
    # seed and base, so the two definitions of bootstrap_lib coincide.
    sd = skill_def_of(res, "meta_fcc.json")
    if sd != "mean_of_ratios":
        raise SystemExit(f"the paper's MSE reduction is mean_of_ratios; the FCC tables were run with {sd}")
    tex = (r"""\begin{table*}[htbp]
  \centering
  \caption{Paired effects of the nine corrected classical bases relative to persistence and between bases, per process and feedback density. (A)~Whole test period: deployed $R^{2}$ of persistence and mean of the classical bases; MSE red., reduction in mean squared error relative to persistence on the same steps, $1-\mathrm{MSE}_{\mathrm{model}}/\mathrm{MSE}_{\mathrm{persistence}}$ for each base and mask (Dow, each seed), averaged over both (\%); $>$/$<$, bases whose own interval lies above / below zero; best$-$second and best$-$worst, paired deployed $R^{2}$ differences between the bases ranked first, second and last on the full test period (EN, ElasticNet; ET, ExtraTrees; HGB, HistGBDT). (B)~Four consecutive test periods (FCC, 18 bins of 144 records, about 18 nominal days each; Dow, nine, nine, nine and eight weeks): range of the MSE reduction over the nine bases (\%) and, in parentheses, the number of bases whose interval lies above / below zero. Brackets, 95\% bootstrap intervals: FCC, ten masks and circular blocks of three bins resampled jointly; Dow, one-week circular blocks with the three seeds; in (B), within each period. 20,000 replicates; intervals are not adjusted for multiplicity.}
  \label{tab:paired_effects}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \textit{(A) Whole test period}\par\smallskip
  """ + panel_a(res) + r"""
  \par\bigskip
  \textit{(B) Four consecutive test periods}\par\smallskip
  """ + panel_b(res) + r"""
\end{table*}
\begin{table*}[htbp]
  \ContinuedFloat
  \centering
  \caption[]{Paired effects of the nine corrected classical bases relative to persistence (continued). (C)~FCC without the predictions made across an interruption of the record longer than 24, 6 or 1~h, and with only the predictions made with no interruption since the newest returned value; the last four columns also leave out the predictions made before the first returned label. MSE reduction (\%) and brackets as in (A); in parentheses, the mean number of scored steps per mask.}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \textit{(C) FCC, predictions made across recording interruptions left out}\par\smallskip
  """ + panel_c(res) + "\n\\end{table*}\n")
    open(os.path.join(out, "table_paired_effects.tex"), "w").write(tex)


# ---------------------------------------------------------------- Dow, every base against persistence
def per_base_dow(res, out):
    e = pd.read_csv(os.path.join(res, "effects_vs_persistence_dow.csv"))
    lines = []
    fam_prev = None
    for _, x in e.iterrows():
        if fam_prev is not None and x.family != fam_prev:
            lines.append("\\midrule")
        fam_prev = x.family
        dk = "two" if not pd.isna(x.get("skill_lo_two", np.nan)) else "blk"
        lines.append(f"{NAME.get(x.base, x.base)} & {f3(x.r2_model)} & {fsgn(x.dr2)} {ci3(x[f'dr2_lo_{dk}'], x[f'dr2_hi_{dk}'])} & "
                     f"{pc(x.skill, 1)} {ci_pc(x[f'skill_lo_{dk}'], x[f'skill_hi_{dk}'], 1)} & "
                     f"{pc(x.skill_rep_sd, 1)} \\\\")
    tex = r"""\begin{table}[htbp]
  \centering
  \caption{Dow: paired deployed effects relative to persistence (628 validation assays, persistence
  $R^{2}=""" + f"{e.r2_pers.iloc[0]:.3f}" + r"""$). Brackets, 95\% intervals from one-week circular blocks with the three seeds
  resampled (20,000 replicates); seed SD, standard deviation over seeds of the MSE reduction.}
  \label{tab:supp_dow_paired}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{@{}l c c c c@{}}
    \toprule
    Base & $R^{2}$ & $\Delta R^{2}$ vs persistence & MSE red.\ (\%) & Seed SD \\
    \midrule
""" + "\n".join("    " + l for l in lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    open(os.path.join(out, "table_supp_dow_paired.tex"), "w").write(tex)


# ---------------------------------------------------------------- variable selection per process
SEL_NAME = {"all": "All features", "lasso": "LASSO", "prune_lasso": "Prune+LASSO", "stability": "Stability",
            "kiv_stability": "KIV stability", "corr_topk": "Corr.\\ top-$k$", "mutual_info": "Mutual info.",
            "tree_importance": "Tree importance", "collinearity_prune": "Collinearity prune"}
SEL_ORDER = ["lasso", "prune_lasso", "stability", "kiv_stability", "collinearity_prune", "corr_topk", "mutual_info",
             "tree_importance"]


def fs_tables(res, out, d_key="two"):
    """Per-process variable-selection effects: five-base mean deployed change versus all features.
    Dow and FCC 1-10% with two-stage intervals; FCC 20-50% cell level (mean over bases, range over the three masks)."""
    dow = pd.read_csv(os.path.join(res, "fs_effects_mean5_dow.csv"))
    fcc = pd.read_csv(os.path.join(res, "fs_effects_mean5_fcc.csv"))
    fdense = os.path.join(res, "fs_effects_cell_level_fcc_dense.csv")
    dense = pd.read_csv(fdense) if os.path.exists(fdense) else None
    rets = sorted(fcc.ret.unique(), reverse=True)
    drets = sorted(dense.ret.unique(), reverse=True) if dense is not None else []
    cols = ([("Dow", "ci", dow)] + [(f"{r:g}\\%", "cell", dense[dense.ret == r]) for r in drets]
            + [(f"{r:g}\\%", "ci", fcc[fcc.ret == r]) for r in rets])
    B = 20000

    def top(kind, df, s):
        x = df[df.selector == s]
        if x.empty:
            return "---"
        x = x.iloc[0]
        if kind == "cell":
            return fsgn(x.d_dep_mean5)
        lo, hi = x[f"d_dep_mean5_lo_{d_key}"], x[f"d_dep_mean5_hi_{d_key}"]
        return fsgn(x.d_dep_mean5) + ("$^{*}$" if (lo > 0 or hi < 0) else "")

    def bottom(kind, df, s):
        x = df[df.selector == s]
        if x.empty:
            return ""
        x = x.iloc[0]
        if kind == "cell":
            return f"({fsgn(x.d_dep_mask_min)}, {fsgn(x.d_dep_mask_max)})"
        return ci3(x[f"d_dep_mean5_lo_{d_key}"], x[f"d_dep_mean5_hi_{d_key}"])

    n_d = len(drets)
    head = ("    & & \\multicolumn{" + str(n_d) + "}{c}{FCC, cell level} & \\multicolumn{" + str(len(rets)) + "}{c}{FCC} \\\\\n"
            f"    \\cmidrule(lr){{3-{2 + n_d}}}\\cmidrule(lr){{{3 + n_d}-{2 + n_d + len(rets)}}}\n"
            "    Selector & " + " & ".join(c for c, _, _ in cols) + " \\\\\n")
    base_cap = (r"Variable selection per process: change in deployed $R^{2}$ relative to all features, mean over five "
                r"classical bases (Ridge, ElasticNet, RandomForest, XGBoost, HistGBDT), paired on the same masks or seeds "
                r"and time blocks. Dow, three seeds and one-week blocks; FCC 1--10\%, three masks and blocks of three 144-record "
                r"bins (about three nominal days) "
                rf"resampled jointly ({B:,} replicates); FCC 20--50\%, cell level without intervals. ")
    # main text: Dow and three FCC levels, one column wide
    mcols = [("Dow", "ci", dow)] + [(f"{r:g}\\%", "ci", fcc[fcc.ret == r]) for r in MAIN_FCC]
    if any(df.empty for _, _, df in mcols):
        raise SystemExit(f"fs_tables: FCC levels {MAIN_FCC} not all in fs_effects_mean5_fcc.csv")
    mcap = (r"Variable selection per process: change in deployed $R^{2}$ versus all features, mean over five classical "
            r"bases; $^{*}$, the 95\% interval excludes zero. All retention levels and the intervals in Table~S4.")
    mlines = [f"{SEL_NAME[s_]} & " + " & ".join(top(k, df, s_) for _, k, df in mcols) + " \\\\" for s_ in SEL_ORDER]
    tex = (f"\\begin{{table}}[t]\n  \\centering\n  \\caption{{{mcap}}}\n  \\label{{tab:fs_per_process}}\n  \\footnotesize\n"
           f"  \\begin{{tabular*}}{{\\columnwidth}}{{@{{\\extracolsep{{\\fill}}}}l{'c' * len(mcols)}@{{}}}}\n    \\toprule\n"
           f"    & & \\multicolumn{{{len(MAIN_FCC)}}}{{c}}{{FCC}} \\\\\n    \\cmidrule(l){{3-{2 + len(MAIN_FCC)}}}\n"
           "    Selector & " + " & ".join(c for c, _, _ in mcols) + " \\\\\n    \\midrule\n"
           + "\n".join("    " + l for l in mlines) + "\n    \\bottomrule\n  \\end{tabular*}\n\\end{table}\n")
    open(os.path.join(out, "table_fs_per_process.tex"), "w").write(tex)
    # Supplementary Material: every level, with the intervals or mask ranges on a second line
    lines = []
    for s_ in SEL_ORDER:
        lines.append(f"{SEL_NAME[s_]} & " + " & ".join(top(k, df, s_) for _, k, df in cols) + " \\\\")
        lines.append(" & " + " & ".join("{\\scriptsize " + bottom(k, df, s_) + "}" for _, k, df in cols) + " \\\\")
    cap = base_cap + (r"Second line: 95\% interval (Dow, FCC 1--10\%) or the range of the five-base mean over the "
                      r"three masks (FCC 20--50\%). $^{*}$, the interval excludes zero.")
    tex = (f"\\begin{{table*}}[t]\n  \\centering\n  \\caption{{{cap}}}\n  \\label{{tab:supp_fs_per_process}}\n"
           f"  \\footnotesize\n  \\setlength{{\\tabcolsep}}{{2.5pt}}\n"
           f"  \\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}l {'c' * len(cols)}@{{}}}}\n    \\toprule\n"
           + head + "    \\midrule\n" + "\n".join("    " + l for l in lines) +
           "\n    \\bottomrule\n  \\end{tabular*}\n\\end{table*}\n")
    open(os.path.join(out, "table_supp_fs_per_process.tex"), "w").write(tex)


# ---------------------------------------------------------------- Dow correction rules on HistGBDT
RULE_TEX = {"ema_adaptive": "Training-calibrated EMA", "obl_constK_0.74": "OBL, constant $K=0.74$",
            "obl_constK_0.83": "OBL, constant $K=0.83$", "persistence": "Persistence (no model)",
            "qin_obl": "Decreasing $K=1/(n{+}1)$", "static": "Static base"}
RULE_ROWS = ["ema_adaptive", "obl_constK_0.74", "obl_constK_0.83", "qin_obl", "persistence", "static"]


def dow_rules_table(res, out, base="HistGBDT"):
    d = pd.read_csv(os.path.join(res, f"rules_dow_{base}.csv"))
    d = d[d.basis == 628].set_index("rule")
    with_rmse = "rmse" in d.columns
    n = int(d.n_eval.iloc[0])
    order = sorted(RULE_ROWS, key=lambda k: -d.loc[k, "r2"])
    if order != RULE_ROWS:
        raise SystemExit(f"rule order by R2 changed: {order}")
    ref = "ema_adaptive"
    lines = []
    for k in order:
        r = d.loc[k]
        mr = "0" if k == "persistence" else f"{r.mse_red_vs_pers_pct:+.1f}".replace("-", "$-$")
        last = "---" if k == ref else f"{fsgn(r.d_r2)} [{fsgn(r.d_r2_lo_two)}, {fsgn(r.d_r2_hi_two)}]"
        cells = [RULE_TEX[k], f"{r.r2:.3f}"] + ([f"{r.rmse:.3f}"] if with_rmse else []) + [mr, last]
        lines.append("    " + " & ".join(cells) + " \\\\")
    spec, head = (("@{}l ccc c@{}", r"Predictor & $R^{2}$ & RMSE & MSE red. (\%) & Calibrated EMA $-$ predictor \\")
                  if with_rmse else
                  ("@{}l cc c@{}", r"Predictor & $R^{2}$ & MSE red. (\%) & Calibrated EMA $-$ predictor \\"))
    tex = "\n".join([
        r"\begin{table}[htbp]", r"  \centering",
        r"  \caption{Dow correction rules on " + base + f" (all {n} scored validation assays; the first assay's "
        r"persistence prediction is the last training label). MSE red., reduction in mean squared error relative "
        r"to persistence (\%). Last column, training-calibrated EMA $R^{2}$ minus rule $R^{2}$ (computed before "
        r"rounding), with 95\% paired circular block bootstrap interval over calendar weeks (one-week blocks, 20,000 "
        r"replicates, percentile).}",
        r"  \label{tab:supp_dow_rules}", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{" + spec + "}", r"    \toprule", "    " + head, r"    \midrule"] + lines +
        [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""])
    open(os.path.join(out, "table_supp_dow_rules.tex"), "w").write(tex)


# ---------------------------------------------------------------- decoupling, three canonical masks
def decouple_table(res, out):
    d = pd.read_csv(os.path.join(res, "decouple_effects_fcc_m3.csv"))
    m = d[d.base.isin(["mean", "mean9"])].sort_values("ret", ascending=False)
    nb, nm = int(m.n_bases.iloc[0]), int(m.n_masks.iloc[0])
    if (nb, nm) != (9, 3):
        raise SystemExit(f"decoupling: expected nine bases and three masks, found {nb} and {nm}")
    lines = [f"{r.ret:g}\\% & {f3(r.dep_joint)} & {f3(r.dep_X)} & {f3(r.dep_Y)} \\\\" for _, r in m.iterrows()]
    tex = r"""\begin{table}[htbp]
  \centering
  \caption{Decoupling training-label density from feedback density (FCC, nine classical bases, deployed $R^{2}$ mean over the bases and the three canonical masks). Joint: both at the row's retention. Cell X: training fixed at $50\%$, feedback swept. Cell Y: feedback fixed at $50\%$, training swept.}
  \label{tab:supp_decouple}
  \small
  \begin{tabular}{@{}r c c c@{}}
    \toprule
    Retention & Joint & Cell X (train@50\%) & Cell Y (feedback@50\%) \\
    \midrule
""" + "\n".join("    " + l for l in lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    open(os.path.join(out, "table_supp_decouple.tex"), "w").write(tex)


# ---------------------------------------------------------------- text values
def v10(x):
    return f"{float(x):.10f}".rstrip("0").rstrip(".") if not isinstance(x, str) else x


def text_values(res, out):
    V = []

    def put(key, printed, value, what):
        V.append(dict(key=key, printed=printed, value=v10(value), definition=what))

    def need(cond, msg):
        if not cond:
            raise SystemExit("text check failed: " + msg)

    rd = lambda f: pd.read_csv(os.path.join(res, f))
    p0 = lambda x: f"{100 * x:.0f}"                                          # percent, integer
    p1 = lambda x: f"{100 * x:.1f}" if abs(100 * x) < 1.95 else f"{100 * x:.0f}"   # percent, the tables' rule
    n3 = lambda x: f"{x:.3f}"
    s2 = lambda x: f"{x:+.2f}"

    # --- Dow, every base against persistence (Section 4.1; supplementary Dow paragraph)
    e = rd("effects_vs_persistence_dow.csv").set_index("base")
    need(len(e) == 18, "Dow: not eighteen bases")
    ahead = e.skill > 0
    above = sorted(e.index[e.skill_lo_two > 0])
    below = sorted(e.index[e.skill_hi_two < 0])
    put("dow_n_bases_lower_mse_than_persistence", str(int(ahead.sum())), int(ahead.sum()),
        "Dow: corrected bases (of 18) with a lower mean squared error than persistence (seed means, 628 assays)")
    put("dow_n_bases_interval_above_zero", str(len(above)), len(above),
        "Dow: bases whose 95% interval of the MSE reduction lies above zero (" + ", ".join(above) + ")")
    put("dow_bases_interval_below_zero", ", ".join(below), len(below), "Dow: bases whose interval lies below zero")
    h = e.loc["HistGBDT"]
    put("dow_hgb_mse_red_pct", p0(h.skill), 100 * h.skill, "Dow, HistGBDT: reduction in MSE relative to persistence (%)")
    put("dow_hgb_mse_red_lo_pct", p0(h.skill_lo_two), 100 * h.skill_lo_two, "its 95% interval, lower end (%)")
    put("dow_hgb_mse_red_hi_pct", p0(h.skill_hi_two), 100 * h.skill_hi_two, "its 95% interval, upper end (%)")
    put("dow_hgb_dr2_vs_pers_lo", s2(h.dr2_lo_two), h.dr2_lo_two,
        "Dow, HistGBDT: 95% interval of the deployed R2 gain over persistence, lower end")
    put("dow_hgb_dr2_vs_pers_hi", s2(h.dr2_hi_two), h.dr2_hi_two, "the same, upper end")
    behind = e.index[~ahead].tolist()
    need(sorted(behind) == sorted(["Ridge", "Transformer", "DLinear"]), f"Dow: bases behind persistence {behind}")
    for b in ("Ridge", "Transformer", "DLinear"):
        put(f"dow_{b}_mse_increase_pct", p0(-e.loc[b, "skill"]), -100 * e.loc[b, "skill"],
            f"Dow, {b}: increase in MSE over persistence (%)")
    pd_ = rd("panel_skill_dow.csv").iloc[0]
    put("dow_classical9_mse_red_pct", p0(pd_.panel_skill), 100 * pd_.panel_skill,
        "Dow: reduction in MSE relative to persistence, mean of the nine classical bases (%)")
    put("dow_classical9_mse_red_lo_pct", p0(pd_.panel_skill_lo_two), 100 * pd_.panel_skill_lo_two, "its 95% interval, lower end (%)")
    put("dow_classical9_mse_red_hi_pct", p0(pd_.panel_skill_hi_two), 100 * pd_.panel_skill_hi_two, "its 95% interval, upper end (%)")
    sd_ = rd("subperiods_dow.csv")
    for q in (1, 2, 3, 4):
        g = sd_[(sd_.quarter == q) & sd_.base.isin(CL)]
        need(len(g) == 9, f"Dow period {q}")
        put(f"dow_period{q}_n_classical_behind_persistence", str(int((g.skill < 0).sum())), int((g.skill < 0).sum()),
            f"Dow, test period {q} of 4: classical bases with a higher MSE than persistence")

    # --- Dow: band, best minus second, family gap (Section 4.1, Table 2)
    bsd = rd("best_vs_second_dow.csv")
    bsd = bsd[bsd.pool == "classical"].iloc[0]
    need((bsd.best, bsd.second) == ("HistGBDT", "ExtraTrees"), "Dow: best two classical bases")
    put("dow_best_minus_second", n3(bsd.d_best_second), bsd.d_best_second, "Dow: HistGBDT minus ExtraTrees, deployed R2")
    put("dow_best_minus_second_lo", n3(bsd.d_best_second_lo_two), bsd.d_best_second_lo_two, "its 95% interval, lower end")
    put("dow_best_minus_second_hi", n3(bsd.d_best_second_hi_two), bsd.d_best_second_hi_two, "its 95% interval, upper end")
    put("dow_n_classical_not_separable_from_best", str(int(bsd.n_indist_from_best_two)), int(bsd.n_indist_from_best_two),
        "Dow: classical bases whose interval of the difference from the best contains zero")
    put("dow_classical_band", n3(bsd.band), bsd.band, "Dow: classical band, best minus worst classical base")
    put("dow_classical_band_lo", n3(bsd.band_lo_two), bsd.band_lo_two, "its 95% interval, lower end")
    put("dow_classical_band_hi", n3(bsd.band_hi_two), bsd.band_hi_two, "its 95% interval, upper end")
    fg = rd("family_gap_dow.csv")
    fg = fg[fg.deep_set == "valid deep"].iloc[0]
    put("dow_family_gap", n3(fg.gap), fg.gap, "Dow: classical minus valid deep and recurrent bases, deployed R2 (three-seed mean)")
    put("dow_family_gap_lo", n3(fg.gap_lo_two), fg.gap_lo_two, "its 95% interval over the three seeds, lower end")
    put("dow_family_gap_hi", n3(fg.gap_hi_two), fg.gap_hi_two, "its 95% interval over the three seeds, upper end")

    # --- bands with the degenerate fits (Table 1, Section 4.1)
    bands = rd("bands_with_without_degenerate.csv").set_index(["process", "set"])
    for p in ("Dow", "FCC"):
        x = bands.loc[(p, "all incl. degenerate")]
        put(f"{p.lower()}_static_min_with_degenerate", f"{x.static_min:.2f}", x.static_min,
            f"{p}: lowest static R2 including the degenerate fit")
        for c in ("deployed_min", "deployed_max"):
            need(f"{x[c]:.3f}" == f"{bands.loc[(p, 'all valid'), c]:.3f}", f"{p}: deployed {c} moves with the degenerate fit")
        put(f"{p.lower()}_band_all_with_degenerate", n3(x.deployed_band_3dp), x.deployed_band_3dp,
            f"{p}: deployed band width, all bases including the degenerate fit")
        y = bands.loc[(p, "classical+hybrid incl. degenerate")]
        put(f"{p.lower()}_band_classical_hybrid_with_degenerate", n3(y.deployed_band_3dp), y.deployed_band_3dp,
            f"{p}: deployed band width, classical and hybrid bases including the degenerate fit")
    fb = rd("fcc_bands_per_density.csv")
    fb1 = fb[fb.ret == 1].iloc[0]
    need(fb1.degenerate_deployed.startswith("KSF-Net="), "FCC 1%: the degenerate base is not KSF-Net")
    put("fcc_ret1_ksfnet_deployed", fb1.degenerate_deployed.split("=")[1], float(fb1.degenerate_deployed.split("=")[1]),
        "FCC 1%: deployed R2 of KSF-Net (degenerate static fit), three canonical masks")
    put("fcc_ret1_band_classical_hybrid_valid", n3(fb1.band_classical_hybrid_valid_3dp), fb1.band_classical_hybrid_valid_3dp,
        "FCC 1%: deployed band of the valid classical and hybrid bases")
    put("fcc_ret1_band_classical_hybrid_with_ksfnet", n3(fb1.band_classical_hybrid_incl_3dp), fb1.band_classical_hybrid_incl_3dp,
        "FCC 1%: the same band including KSF-Net")

    # --- FCC against persistence and between bases (Section 4.3, supplementary FCC paragraph, Table 2)
    ps = rd("panel_skill_fcc.csv").set_index("ret")
    r = ps.loc[50.0]
    need(r.panel_skill < 0, "FCC 50%: the corrected classical bases are not behind persistence on average")
    put("fcc_ret50_mse_red_pct", p1(-r.panel_skill) + "\\% higher", 100 * r.panel_skill,
        "FCC 50%: reduction in MSE relative to persistence, mean of the nine classical bases, ten masks (%; negative, "
        "printed as the increase)")
    r = ps.loc[10.0]
    put("fcc_ret10_mse_red_pct", p1(r.panel_skill), 100 * r.panel_skill,
        "FCC 10%: reduction in MSE relative to persistence, mean of the nine classical bases, ten masks (%)")
    put("fcc_ret10_mse_red_lo_pct", p1(r.panel_skill_lo_two), 100 * r.panel_skill_lo_two, "its 95% interval, lower end (%)")
    put("fcc_ret10_mse_red_hi_pct", p1(r.panel_skill_hi_two), 100 * r.panel_skill_hi_two, "its 95% interval, upper end (%)")
    r = ps.loc[1.0]
    put("fcc_ret1_mse_red_pct", p1(r.panel_skill), 100 * r.panel_skill,
        "FCC 1%: reduction in MSE relative to persistence, mean of the nine classical bases, ten masks (%)")
    need(all(ps.loc[l, "panel_skill_lo_two"] > 0 for l in (5.0, 3.0, 2.0, 1.0)) and
         all(ps.loc[l, "panel_skill_lo_two"] <= 0 for l in (50.0, 30.0, 20.0, 10.0)),
         "FCC: the mean reduction is not distinguishable from zero exactly from 5% down")
    put("fcc_ret1_n_classical_interval_above_zero", str(int(ps.loc[1.0, "n_classical_skill_ci_above0"])),
        int(ps.loc[1.0, "n_classical_skill_ci_above0"]), "FCC 1%: classical bases whose interval lies above zero")
    sf = rd("subperiods_fcc.csv")
    sf = sf[sf.base.isin(CL)]
    need(all(sf[sf.ret <= 3].skill > 0) and (sf[sf.ret == 5].skill <= 0).any(),
         "FCC: every classical base ahead in every period exactly from 3% down")
    n50 = sorted({int((g.skill_hi < 0).sum()) for _, g in sf[sf.ret == 50].groupby("quarter")})
    put("fcc_ret50_n_classical_behind_per_period", "two or three" if n50 == [2, 3] else str(n50), "/".join(map(str, n50)),
        "FCC 50%: classical bases with an interval below zero, per test period (range over the four periods)")
    bsf = rd("best_vs_second_fcc.csv")
    bsf = bsf[bsf.pool == "classical"].set_index("ret")
    need(len(bsf) == 8 and all((bsf.d_best_second_lo_two <= 0) & (bsf.d_best_second_hi_two >= 0)),
         "FCC: the best two classical bases separable at some density")
    b1 = bsf.loc[1.0]
    need(abs(b1.d_best_second) < 0.001, "FCC 1%: best minus second not below 0.001")
    need(int(b1.n_indist_from_best_two) == 8, "FCC 1%: a classical base separable from the best")
    put("fcc_ret1_best_minus_second", n3(b1.d_best_second), b1.d_best_second, "FCC 1%: best minus second classical base, deployed R2")
    put("fcc_ret1_best_minus_second_lo", n3(b1.d_best_second_lo_two), b1.d_best_second_lo_two, "its 95% interval, lower end")
    put("fcc_ret1_best_minus_second_hi", n3(b1.d_best_second_hi_two), b1.d_best_second_hi_two, "its 95% interval, upper end")
    put("fcc_ret1_n_other_classical_not_separable", "at $1\\%$ none of the other classical bases can be separated from the best",
        int(b1.n_indist_from_best_two),
        "FCC 1%: other classical bases whose interval of the difference from the best contains zero (of eight)")

    # --- variable selection (Section 4.2)
    fsd = rd("fs_effects_dow.csv").set_index(["selector", "base"])
    for sel in ("mutual_info", "corr_topk"):
        r = fsd.loc[(sel, "Ridge")]
        put(f"fs_dow_ridge_{sel}", n3(r.d_dep), r.d_dep, f"Dow, Ridge: change in deployed R2 from {sel} relative to all features")
        put(f"fs_dow_ridge_{sel}_lo", n3(r.d_dep_lo_two), r.d_dep_lo_two, "its 95% interval, lower end")
        put(f"fs_dow_ridge_{sel}_hi", n3(r.d_dep_hi_two), r.d_dep_hi_two, "its 95% interval, upper end")
    r = fsd.loc[("collinearity_prune", "Ridge")]
    need(r.d_dep_hi_two < 0, "Dow, Ridge: the interval of collinearity_prune does not lie below zero")
    put("fs_dow_ridge_collinearity_prune_drop", n3(-r.d_dep), -r.d_dep,
        "Dow, Ridge: decrease in deployed R2 from collinearity_prune relative to all features")
    put("fs_dow_ridge_collinearity_prune_drop_lo", n3(-r.d_dep_hi_two), -r.d_dep_hi_two, "its 95% interval, lower end")
    put("fs_dow_ridge_collinearity_prune_drop_hi", n3(-r.d_dep_lo_two), -r.d_dep_lo_two, "its 95% interval, upper end")
    m5d = rd("fs_effects_mean5_dow.csv").set_index("selector")
    need(len(m5d) == 8 and all((m5d.d_dep_mean5_lo_two <= 0) & (m5d.d_dep_mean5_hi_two >= 0)),
         "Dow: a selector's five-base interval excludes zero")
    for sel in ("corr_topk", "mutual_info"):
        r = m5d.loc[sel]
        put(f"fs_dow_mean5_{sel}", n3(r.d_dep_mean5), r.d_dep_mean5, f"Dow: five-base mean change in deployed R2 from {sel}")
        put(f"fs_dow_mean5_{sel}_lo", n3(r.d_dep_mean5_lo_two), r.d_dep_mean5_lo_two, "its 95% interval, lower end")
        put(f"fs_dow_mean5_{sel}_hi", n3(r.d_dep_mean5_hi_two), r.d_dep_mean5_hi_two, "its 95% interval, upper end")
    m5f = rd("fs_effects_mean5_fcc.csv")
    need(len(m5f) == 40 and not (m5f.d_dep_mean5_lo_two > 0).any(), "FCC 1-10%: a selector raises the five-base mean")
    uni = m5f[m5f.selector.isin(["corr_topk", "mutual_info"])]
    need(all(uni.d_dep_mean5_hi_two < 0) and len(uni) == 10, "FCC 1-10%: a univariate filter's interval includes zero")
    for lev in (10.0, 2.0, 1.0):
        loss = sorted(-uni[uni.ret == lev].d_dep_mean5)
        put(f"fs_fcc_ret{lev:g}_univariate_loss_min", n3(loss[0]), loss[0],
            f"FCC {lev:g}%: smaller five-base loss of deployed R2 of the two univariate filters")
        put(f"fs_fcc_ret{lev:g}_univariate_loss_max", n3(loss[1]), loss[1], "the larger one")
    for sel in ("lasso", "prune_lasso"):
        need(all((m5f[m5f.selector == sel].d_dep_mean5_lo_two <= 0) & (m5f[m5f.selector == sel].d_dep_mean5_hi_two >= 0)),
             f"FCC: {sel} distinguishable from all features")
    dense = rd("fs_effects_cell_level_fcc_dense.csv")
    need(len(dense) == 24 and all(dense.d_dep_mean5 < 0), "FCC 20-50%: a selector does not lower the five-base mean")
    lo_dense = -dense.d_dep_mean5.min()
    put("fs_fcc_dense_max_loss", n3(lo_dense), lo_dense, "FCC 20-50%: largest five-base loss of deployed R2 of any selector")
    put("fs_gap_fcc_ret2_h", f"{GAP_H[2.0]:.1f}", GAP_H[2.0], "FCC 2%: mean gap between returned labels (h)")

    # --- Dow correction rules on HistGBDT (Section 4.4; supplementary Dow paragraph)
    ru = rd("rules_dow_HistGBDT.csv")
    ru = ru[ru.basis == 628].set_index("rule")
    for k, nm in (("ema_adaptive", "training-calibrated EMA"), ("obl_constK_0.83", "constant gain K = 0.83"),
                  ("obl_constK_0.74", "constant gain K = 0.74"), ("qin_obl", "decreasing gain"),
                  ("persistence", "persistence"), ("static", "static base")):
        put(f"dow_hgb_r2_{k}", n3(ru.loc[k, "r2"]), ru.loc[k, "r2"], f"Dow, HistGBDT, 628 assays: deployed R2 of the {nm}")
    k83 = ru.loc["obl_constK_0.83"]
    put("dow_hgb_ema_minus_k083_lo", f"{k83.d_r2_lo_two:+.3f}", k83.d_r2_lo_two,
        "Dow, HistGBDT: 95% interval of the training-calibrated EMA minus constant gain K = 0.83, lower end")
    put("dow_hgb_ema_minus_k083_hi", f"{k83.d_r2_hi_two:+.3f}", k83.d_r2_hi_two, "the same, upper end")
    for k in ("obl_constK_0.83", "obl_constK_0.74"):
        need(ru.loc[k, "d_r2_lo_two"] <= 0 <= ru.loc[k, "d_r2_hi_two"], f"Dow: the interval of {k} excludes zero")

    # --- decoupling (supplement): the two bounds of the text
    dc = rd("decouple_effects_fcc_m3.csv")
    m = dc[dc.base.isin(["mean", "mean9"])].sort_values("ret", ascending=False)
    dev = (m.dep_X - m.dep_joint).values
    i = int(np.argmax(np.abs(dev)))
    bound = math.ceil(round(abs(dev[i]) * 1000, 6)) / 1000
    put("decouple_trainfix_max_dev", f"{bound:.3f}", abs(dev[i]),
        f"FCC, three canonical masks: largest |cell X - joint| over the levels (at {m.ret.iloc[i]:g}%), rounded up")
    y50, y1 = float(m[m.ret == 50].dep_Y.iloc[0]), float(m[m.ret == 1].dep_Y.iloc[0])
    put("decouple_feedfix_deployed_drop", f"{round(y50, 3) - round(y1, 3):.3f}", y50 - y1,
        "FCC, three canonical masks: cell Y at 50% minus cell Y at 1% (feedback fixed at 50%; printed values)")

    with open(os.path.join(out, "text_values.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "printed", "value", "definition"], lineterminator="\n")
        w.writeheader()
        w.writerows(V)
    return len(V)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=os.path.join("analysis", "statistics", "tables"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paired_effects_table(a.tables, a.out)
    per_base_dow(a.tables, a.out)
    fs_tables(a.tables, a.out)
    dow_rules_table(a.tables, a.out)
    decouple_table(a.tables, a.out)
    n = text_values(a.tables, a.out)
    print(f"6 tables and {n} text values -> {a.out}")


if __name__ == "__main__":
    main()
