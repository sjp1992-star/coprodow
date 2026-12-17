#!/usr/bin/env python3
"""The tables and quoted numbers of the model-updating comparison, from the summaries in tables/.

  python analysis/updating/make_updating_tables.py [--tables DIR] [--results DIR] --out DIR

Inputs (tables/ holds those of the runs used for the paper):
  vs_ema.csv          updating_analyze.py: every method against the static base with the training-calibrated EMA,
                      mean, min and max over the feedback masks, and the number of masks it wins
  robust.csv          updating_analyze.py: the same with the innovation clip on every method (outlier scenario),
                      and the clipped EMA against the unclipped one without outliers (the cost of the clip)
  excess.csv          updating_analyze.py: excess MSE of each method under each injected change, relative to its
                      run without the change (% of the EMA's clean MSE)
  regime_gain_step_breakeven.csv, regime_gain_drift_breakeven.csv
                      updating_regime.py: drift-size sweep with the PLS base, relative gain change at which the
                      updating method selected on training data, used alone, overtakes the EMA
  cells.csv           cell_summary.py: per cell alpha_hat, components, counts and the clean R^2 of the static base
                      and of the EMA
  results/sparse_lab/fcc_sparse_lab_classical.csv, dow_real_cadence_classical.csv (--results): the main sweeps,
                      which the clean control must reproduce

Writes table_drift_updating.tex (the comparison of Section 4.5), table_supp_drift_ema.tex,
table_supp_drift_threshold.tex and text_values.csv: every number the text quotes from these files, as printed,
with its definition.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np
import pandas as pd

SETTINGS = [("fcc", 10.0), ("fcc", 1.0), ("dow", 1.0), ("dow", 4.0)]
SET_LABEL = {("fcc", 10.0): "FCC, 10\\% (1.7\\,h)", ("fcc", 1.0): "FCC, 1\\% (17\\,h)",
             ("dow", 1.0): "Dow, every assay (9.5\\,h)", ("dow", 4.0): "Dow, every 4th assay (38\\,h)"}
COLS = [("none", 0.0, "No drift"), ("bias_step", 1.0, "Offset step"), ("gain_step", 0.5, "Gain $+50\\%$"),
        ("gain_step", -0.5, "Gain $-50\\%$"), ("gain_drift", 1.0, "Drift $+100\\%$"),
        ("gain_drift", -1.0, "Drift $-100\\%$"), ("outliers", 5.0, "Outliers$^{a}$")]
PURE = [("PLS", "rpls", "EW-RPLS"), ("PLS", "mwpls", "MW-PLS"), ("HistGBDT", "mwgb", "MW-HistGBDT$^{b}$")]
DECREASE = {("gain_step", -0.5), ("gain_drift", -1.0)}
TH_ORDER = [("fcc", d) for d in (50.0, 20.0, 10.0, 5.0, 2.0, 1.0)] + [("dow", d) for d in (1.0, 2.0, 3.0, 4.0, 6.0)]
TH_LABEL = {("fcc", 50.0): "FCC, 50\\%", ("fcc", 20.0): "FCC, 20\\%", ("fcc", 10.0): "FCC, 10\\%",
            ("fcc", 5.0): "FCC, 5\\%", ("fcc", 2.0): "FCC, 2\\%", ("fcc", 1.0): "FCC, 1\\%",
            ("dow", 1.0): "Dow, every assay", ("dow", 2.0): "Dow, every 2nd", ("dow", 3.0): "Dow, every 3rd",
            ("dow", 4.0): "Dow, every 4th", ("dow", 6.0): "Dow, every 6th"}

CAPTION_MAIN = (
    "Model updating against the paper's static base with training-calibrated EMA under injected drift. Entries are "
    "the change in deployment MSE in percent (negative: updating better), averaged over the feedback masks (FCC: "
    "three canonical masks; Dow, every assay: one record; Dow, every 4th assay: three offsets); the $R^{2}$ rows give "
    "the reference, computed on the drifted target (a drift that adds variance can raise it). For every 4th Dow assay "
    "the base is retrained and $\\hat{\\alpha}$ re-selected on the thinned training labels, whereas the thinned "
    "schedules of Section~4.3 of the main text keep the base and hold $\\hat{\\alpha}$ at $0.50$; in both, "
    "only the assays not returned are scored. All hyperparameters are selected on training data. $^{a}$Every method "
    "and its reference carry the same innovation clip (three robust standard deviations); the $R^{2}$ is that of the "
    "clipped EMA. $^{b}$Relative to static HistGBDT with EMA.")
CAPTION_EMA = (
    "The training-calibrated EMA under gain changes and gross laboratory errors. $b$ and $a$: coefficients of the "
    "excess MSE, $am+bm^{2}$, under a gain step of relative size $m$, as fractions of the EMA's clean MSE; exact for "
    "the EMA, fitted from $m=0,\\pm0.5$ for the updating methods (EW-RPLS / MW-PLS on PLS, MW-HistGBDT on HistGBDT). "
    "$\\pm50\\%$: change in the EMA's MSE under a gain step of that size. Outliers: $5\\%$ of the returned values "
    "shifted by $\\pm5\\sigma_y$; $R^{2}$ of the EMA without and with the innovation clip, and the MSE change that "
    "the clip costs on clean data.")
CAPTION_TH = (
    "Drift-size sweep with the PLS base: relative gain change (\\%) beyond which the updating method selected on "
    "training data, used alone, has a lower deployment MSE than the training-calibrated EMA, by linear interpolation "
    "between the sweep sizes ($-100$, $-50$, $-25$, $0$, $+25$, $+50$, $+100$, $+200$, $+400\\%$). ``any'': updating "
    "is better at every size; ---: not within the sweep. Bold: the settings of Table~\\ref{tab:supp_drift_main}. "
    "For FCC the mean interval is nominal, $10$~min divided by the retention.")


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= np.isclose(df[k].astype(float), v) if isinstance(v, float) else (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise SystemExit(f"expected one row for {kw}, found {int(m.sum())}")
    return df[m].iloc[0]


# ------------------------------------------------------------------------------------------- Table S24 (Section 4.5)
def alone(vs, rob, base, method, proc, dens, scen, size):
    """Updating alone against the static base + EMA; the outlier column is the clipped comparison."""
    if scen == "outliers":
        return one(rob, process=proc, density=dens, base_model=base, scenario="outliers", method=method + "_rob",
                   ref="ema_rob")
    return one(vs, process=proc, density=dens, base_model=base, scenario=scen, size=size, method=method, ref="ema")


def control_r2(vs, rob, base, proc, dens, scen, size):
    if scen == "outliers":
        return float(one(rob, process=proc, density=dens, base_model=base, scenario="outliers",
                         method="ema_rob")["r2"])
    g = vs[(vs.process == proc) & np.isclose(vs.density, dens) & (vs.base_model == base) & (vs.scenario == scen)
           & np.isclose(vs["size"], size)]
    return float(g.ref_r2.mean())


def table_main(vs, rob):
    lines = ["\\begin{table}[htbp]", "  \\centering", f"  \\caption{{{CAPTION_MAIN}}}", "  \\label{tab:supp_drift_main}",
             "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}",
             "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "r" * len(COLS) + "@{}}", "\\toprule",
             "Method & " + " & ".join(c[2] for c in COLS) + " \\\\", "\\midrule"]
    for k, (proc, dens) in enumerate(SETTINGS):
        if k:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{{len(COLS) + 1}}}{{l}}{{\\textit{{{SET_LABEL[(proc, dens)]}}}}} \\\\")
        for base in ("PLS", "HistGBDT"):
            r2 = [f"{control_r2(vs, rob, base, proc, dens, s, z):.3f}" for s, z, _ in COLS]
            lines.append(f"\\quad $R^2$, static {base} + EMA & " + " & ".join(r2) + " \\\\")
        for base, arm, lab in PURE:
            vals = [f"${alone(vs, rob, base, arm, proc, dens, s, z).rel_mean:+.0f}$" for s, z, _ in COLS]
            lines.append(f"\\quad {lab} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "  \\end{tabular*}", "\\end{table}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------- supplementary tables
sig = lambda x: f"${x:.2f}$" if x >= 0 else f"$-{abs(x):.2f}$"
pct = lambda x: f"${x:+.1f}$" if x >= 0 else f"$-{abs(x):.1f}$"


def ab(exc, base, proc, dens, method):
    """Excess MSE a m + b m^2 from the gain steps m = +-0.5 (fractions of the EMA's clean MSE)."""
    e = {z: float(one(exc, base_model=base, process=proc, density=dens, scenario="gain_step", size=z,
                      method=method)["excess"]) / 100 for z in (0.5, -0.5)}
    return e[0.5] - e[-0.5], 2 * (e[0.5] + e[-0.5]), e


def gate(rob, base, proc, dens):
    """R^2 of the EMA under outliers without and with the clip, and the clip's cost on clean data (%)."""
    o = one(rob, base_model=base, process=proc, density=dens, scenario="outliers", method="ema_rob", ref="ema")
    c = one(rob, base_model=base, process=proc, density=dens, scenario="none", method="ema_rob", ref="ema")
    return float(o["ref_r2"]), float(o["r2"]), float(c["rel_mean"])


def table_ema(exc, rob):
    rows = []
    for k, s in enumerate(SETTINGS):
        if k:
            rows.append("    \\addlinespace")
        for base in ("PLS", "HistGBDT"):
            a_e, b_e, e = ab(exc, base, *s, "ema")
            if base == "PLS":
                bu = f"{sig(ab(exc, base, *s, 'rpls')[1])} / {sig(ab(exc, base, *s, 'mwpls')[1])}"
            else:
                bu = sig(ab(exc, base, *s, "mwgb")[1])
            u, g, c = gate(rob, base, *s)
            rows.append(f"    {SET_LABEL[s] if base == 'PLS' else ''} & {base} & {sig(b_e)} & {sig(a_e)} & {bu} & "
                        f"{pct(100 * e[0.5])} & {pct(100 * e[-0.5])} & {sig(u)} & ${g:.3f}$ & {pct(c)} \\\\")
    head = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{CAPTION_EMA}}}", "\\label{tab:supp_drift_ema}",
            "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrrr@{}}", "\\toprule",
            " & & \\multicolumn{5}{c}{Gain step} & \\multicolumn{3}{c}{Outliers} \\\\",
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-10}",
            "Setting & Base & $b$ & $a$ & $b$, updating & $+50\\%$ & $-50\\%$ & $R^{2}$ & $R^{2}$, clip & Clip cost \\\\",
            "\\midrule"]
    return "\n".join(head + rows + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"]) + "\n"


def thr(brk, sc, proc, dens, col):
    x = float(one(brk[sc], process=proc, density=dens)[col])
    return x                                    # NaN: not within the sweep; 0: better at every size


def thcell(x, sign):
    if math.isnan(x):
        return "---"
    if x == 0:
        return "any"
    return f"${sign}{100 * x:.0f}$"


def gap_text(gap):
    return f"{gap:.2f}" if gap < 1 else (f"{gap:.1f}" if gap < 10 else f"{gap:.0f}")


def table_threshold(brk):
    rows = []
    for s in TH_ORDER:
        gap = float(one(brk["gain_step"], process=s[0], density=s[1])["gap_h"])
        cells = [thcell(thr(brk, sc, *s, c), sg) for sc in ("gain_step", "gain_drift")
                 for c, sg in (("sel_pure_up", "+"), ("sel_pure_down", "-"))]
        name = TH_LABEL[s] if s not in SETTINGS else "\\textbf{" + TH_LABEL[s] + "}"
        rows.append(f"    {name} & {gap_text(gap)} & " + " & ".join(cells) + " \\\\")
    head = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{CAPTION_TH}}}", "\\label{tab:supp_drift_threshold}",
            "\\footnotesize", "\\begin{tabular}{lrrrrr}", "\\toprule",
            " & & \\multicolumn{2}{c}{Gain step} & \\multicolumn{2}{c}{Gain drift} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
            "Setting & Mean interval (h) & Rise & Fall & Rise & Fall \\\\", "\\midrule"]
    return "\n".join(head + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"


# ------------------------------------------------------------------------------------------- quoted numbers
r5 = lambda x: f"{5 * round(100 * x / 5):d}"


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def text_values(vs, rob, exc, brk, cells, results):
    out = []

    def add(key, printed, value, definition):
        out.append((key, printed, value, definition))

    def need(cond, msg):
        if not cond:
            raise SystemExit(f"text check failed: {msg}")

    # Table S24: 84 comparisons of updating alone with the EMA (outlier column clipped)
    comp = [(base, arm, s, (sc, z), alone(vs, rob, base, arm, *s, sc, z)) for base, arm, _ in PURE for s in SETTINGS
            for sc, z, _ in COLS]
    worse = sum(1 for c in comp if c[4].rel_mean > 0)
    exc_ = [c for c in comp if c[4].rel_mean <= 0]
    drift = [c for c in comp if c[3][0] not in ("none", "outliers")]
    worse_drift = sum(1 for c in drift if c[4].rel_mean > 0)
    need(len(drift) == 60, f"{len(drift)} comparisons under injected drift, not 60")
    add("updating_worse", f"{worse_drift} of the {len(drift)} comparisons under injected drift", worse_drift,
        "Table S24 cells under injected drift (5 drift columns x 4 settings x EW-RPLS, MW-PLS and MW-HistGBDT) where "
        "updating alone has a higher MSE than the EMA")
    not_decrease = [c for c in exc_ if c[3] not in DECREASE]
    need(len(not_decrease) == 1, f"{len(not_decrease)} exceptions are not gain decreases")
    add("exceptions_not_gain_decrease", "all exceptions but one were gain decreases", len(not_decrease),
        "Table S24 cells where updating is better, other than the gain -50% and drift -100% columns")
    # excess MSE of the EMA, a m + b m^2
    AB = {(b, s, m): ab(exc, b, *s, m) for s in SETTINGS for b, ms in (("PLS", ("ema", "rpls", "mwpls")),
                                                                     ("HistGBDT", ("ema", "mwgb"))) for m in ms}
    need(all(AB[(b, ("fcc", 1.0), "ema")][1] > AB[(b, ("fcc", 10.0), "ema")][1] > 0 for b in ("PLS", "HistGBDT")),
         "b of the EMA does not grow from 10% to 1% FCC retention")
    need(all(AB[("PLS", s, m)][1] < AB[("PLS", s, "ema")][1] for s in SETTINGS for m in ("rpls", "mwpls")),
         "PLS updating does not have a smaller b in every setting")
    need(all(AB[("HistGBDT", s, "mwgb")][1] > AB[("HistGBDT", s, "ema")][1] for s in SETTINGS),
         "MW-HistGBDT does not have a larger b in every setting")
    need(all(AB[("PLS", ("dow", d), "ema")][0] < 0 for d in (1.0, 4.0)), "a of the EMA not negative on Dow with PLS")
    add("a_dow_pls_negative", "On Dow with the PLS base, where $a<0$", True, "a of the EMA, Dow with PLS, both settings")
    # drift-size sweep
    sweep = [(r.process, float(r.density)) for r in brk["gain_step"].itertuples()]
    others = [s for s in sweep if s not in SETTINGS and s != ("fcc", 50.0)]
    fin = lambda xs: [x for x in xs if not math.isnan(x)]
    ups = fin([thr(brk, "gain_step", *s, "sel_pure_up") for s in SETTINGS + others])
    dns = fin([thr(brk, "gain_step", *s, "sel_pure_down") for s in SETTINGS + others])
    add("threshold_rise", f"rose by more than roughly ${r5(min(ups))}$--${r5(max(ups))}\\%$",
        f"{100 * min(ups):.0f}-{100 * max(ups):.0f}", "gain rise beyond which updating alone overtakes the EMA, lowest "
        "and highest over the settings of the sweep other than 20 min (gain steps; settings where it does not "
        "overtake within the sweep left out), rounded to 5")
    add("threshold_fall", f"fell by more than roughly ${r5(min(dns))}$--${r5(max(dns))}\\%$",
        f"{100 * min(dns):.0f}-{100 * max(dns):.0f}", "the same for a gain fall")
    gaps = [float(r.gap_h) for r in brk["gain_step"].itertuples()]
    dense_any = all(thr(brk, sc, "fcc", 50.0, c) == 0 for sc in brk for c in ("sel_pure_up", "sel_pure_down"))
    only_dense = all(any(thr(brk, sc, *s, c) != 0 for sc in brk for c in ("sel_pure_up", "sel_pure_down"))
                     for s in sweep if s != ("fcc", 50.0))
    need(dense_any and only_dense and abs(60 * min(gaps) - 20) < 0.5, "the 20-minute setting is not the only 'any'")
    add("only_dense_any", "at every size only when labels returned on average every $20$\\,min", True,
        "threshold 0 in both directions for both scenarios only at 50% FCC retention")
    add("sweep_no_drift_worse", "updating alone is worse than the EMA in every setting of the sweep except $50\\%$ FCC "
        "retention", True, "the same, read at m = 0")
    # outliers without and with the clip
    st = [one(vs, process=p, base_model=b, density=d, scenario="outliers", method="static", ref="ema")
          for p, d in SETTINGS for b in ("PLS", "HistGBDT")]
    need(all(r.rel_mean < 0 and r.wins == r.n_masks and r.r2 > r.ref_r2 for r in st),
         "the uncorrected base is not better than the unclipped EMA on every mask")
    add("ema_worse_than_static_outliers", "with either base the corrected model was then worse than the uncorrected "
        "one", True, "unclipped EMA against the static base under outliers, every setting, base and mask")
    need(all(float(one(vs, process="fcc", base_model="PLS", density=d, scenario="outliers", method=m,
                       ref="ema")["r2"]) < 0 for d in (10.0, 1.0) for m in ("persistence", "rpls", "mwpls")),
         "persistence or a PLS updating method does not fall below zero on FCC")
    add("others_fail_too", "persistence and the PLS updating methods failed in the same way", True,
        "R2 below zero under outliers for persistence, EW-RPLS and MW-PLS at FCC 10% and 1%")
    mw = [one(vs, process=p, base_model="HistGBDT", density=d, scenario="outliers", method="mwgb", ref="ema")
          for p, d in SETTINGS]
    need(all(r.rel_mean < 0 and r.wins == r.n_masks for r in mw), "MW-HistGBDT not better than the unclipped EMA")
    add("mwgb_less_affected", "while moving-window HistGBDT, refitted at most once a day, was less affected",
        f"{min(r.r2 for r in mw):.4f}-{max(r.r2 for r in mw):.4f}", "R2 of MW-HistGBDT under outliers without the "
        "clip, four settings; its MSE is below the unclipped EMA's in every setting and mask")
    G = {(b, s): gate(rob, b, *s) for b in ("PLS", "HistGBDT") for s in SETTINGS}
    cost = [v[2] for v in G.values()]
    add("clip_cost_pct", f"at a cost of up to ${max(cost):.1f}\\%$ in MSE on clean data",
        f"{min(cost):.2f}-{max(cost):.2f}", "MSE change of the clipped against the unclipped EMA without outliers, "
        "eight settings and bases (%)")
    upd = rob[(rob.scenario == "outliers") & rob.method.isin(["rpls_rob", "mwpls_rob", "mwgb_rob"])]
    need((upd.ref == "ema_rob").all(), "clipped updating rows not against the clipped EMA")
    add("clipped_updating_worse", f"updating was worse than the EMA in {int((upd.rel_mean > 0).sum())} of the "
        f"{len(upd)} comparisons", int((upd.rel_mean > 0).sum()), "outlier column of Table S24")
    # the masks behind the means (Table S24 caption)
    nm = {s: sorted(set(vs[(vs.process == s[0]) & np.isclose(vs.density, s[1]) & (vs.scenario != "outliers")]
                        .n_masks)) for s in SETTINGS}
    need(nm == {("fcc", 10.0): [3], ("fcc", 1.0): [3], ("dow", 1.0): [1], ("dow", 4.0): [3]}, f"masks {nm}")
    add("masks", "(FCC: three canonical masks; Dow, every assay: one record; Dow, every 4th assay: three offsets)",
        "3/3/1/3", "number of feedback masks behind each mean of Table S24, without outliers")
    # the clean control reproduces the main sweeps (FCC 10% and 1%, Dow every assay)
    diffs = []
    for r in cells.itertuples():
        if r.process == "dow" and r.density != 1.0:
            continue
        f = "fcc_sparse_lab_classical.csv" if r.process == "fcc" else "dow_real_cadence_classical.csv"
        with open(os.path.join(results, f), newline="") as fh:
            hit = [x for x in csv.DictReader(fh) if x["base_model"] == r.base_model and int(x["seed"]) == r.seed
                   and float(x["param"]) == r.density and x["mode"] == "ema_adaptive"]
        need(len(hit) == 1, f"{f}: {len(hit)} rows for {r.base_model} {r.seed} {r.density}")
        for col, val in (("arrc_r2", r.r2_ema), ("base_test_r2", r.r2_static)):
            s = hit[0][col]
            diffs.append(abs(round(val, decimals(s)) - float(s)))
    need(len(diffs) == 2 * len(cells[(cells.process == "fcc") | np.isclose(cells.density, 1.0)]) and max(diffs) < 1e-12,
         f"control vs main sweeps: {len(diffs)} values, largest difference {max(diffs)}")
    add("control_reproduces_main_sweeps", "it reproduces the submitted deployed $R^{2}$ of PLS and HistGBDT to storage "
        "precision in the three submitted settings", f"{len(diffs) // 2} cells", "clean static and EMA R2 of the "
        "control, rounded as stored, equal to results/sparse_lab (FCC 10% and 1%, three masks; Dow every assay)")
    al = cells[(cells.process == "dow") & np.isclose(cells.density, 4.0)].alpha
    add("alpha_dow_every4th", f"(${al.min():.1f}$--${al.max():.1f}$)", f"{al.min()}-{al.max()}",
        "alpha_hat re-selected on the thinned Dow training labels, every 4th assay, both bases, three offsets")
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=os.path.join(here, "tables"))
    ap.add_argument("--results", default="results/sparse_lab")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = lambda f: pd.read_csv(os.path.join(a.tables, f))
    vs, rob, exc, cells = T("vs_ema.csv"), T("robust.csv"), T("excess.csv"), T("cells.csv")
    brk = {sc: T(f"regime_{sc}_breakeven.csv") for sc in ("gain_step", "gain_drift")}
    for name, text in (("table_drift_updating.tex", table_main(vs, rob)), ("table_supp_drift_ema.tex", table_ema(exc, rob)),
                       ("table_supp_drift_threshold.tex", table_threshold(brk))):
        with open(os.path.join(a.out, name), "w") as f:
            f.write(text)
    tv = text_values(vs, rob, exc, brk, cells, a.results)
    with open(os.path.join(a.out, "text_values.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "printed", "value", "definition"])
        w.writerows(tv)
    print(f"3 tables and {len(tv)} text values in {a.out}")


if __name__ == "__main__":
    main()
