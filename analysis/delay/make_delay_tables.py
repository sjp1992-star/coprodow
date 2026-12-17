"""The supplementary tables on laboratory turnaround, lost and out-of-order results, variable-delay
bias correction, and clustered and process-dependent missingness, and the numbers the text quotes from them.

usage (from the package root):
  python analysis/delay/make_delay_tables.py --out DIR [--inputs analysis/delay/inputs]
         [--manifest results/recon/manifest_release.csv]

Reads the per-base means written by reduce_sweep.py (analysis/delay/inputs/) and the recovered Dow assay
times (results/recon/manifest_release.csv) and writes to DIR:

  supp_turnaround_dow.csv / .tex      table tab:supp_turnaround_dow
  supp_turnaround_fcc.csv / .tex      table tab:supp_turnaround_fcc
  supp_delay_correctors.csv / .tex    table tab:supp_delay_correctors
  supp_missing.csv / .tex             table tab:supp_missing
  text_values.csv                     every number the text quotes from these runs, with its definition
  dow_assay_gaps.csv                  intervals between the scored Dow assays (hours)

Each table CSV has one row per printed cell (panel, row, column, the full-precision value and the cell as
printed); each .tex file holds the tabular environments of the table. Means are over base models of the
per-base means (each base averaged over its three seeds and, for random conditions, its replicates); every
value is rounded once, from full precision. Dow: the ten classical and hybrid bases; FCC: the nine
classical bases. Dow values are R^2, differences of R^2, shares, hours and counts only.
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIXED = ["fixed_0h", "fixed_1h", "fixed_2h", "fixed_4h", "fixed_8h", "fixed_12h", "fixed_24h"]
LEVELS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0]
FCC_EXTRA = ["lognorm_med1h_s0.5", "lognorm_med1h_s1.0", "lognorm_med2h_s0.5", "lognorm_med2h_s1.0",
             "lognorm_med4h_s0.5", "lognorm_med4h_s1.0", "loss10_fixed_0h", "loss30_fixed_0h", "loss50_fixed_0h",
             "loss30_lognorm_med2h_s0.5"]
DOW_LOGN = ["lognorm_med2h_s0.5", "lognorm_med2h_s1.0", "lognorm_med4h_s0.5", "lognorm_med4h_s1.0",
            "lognorm_med8h_s0.5", "lognorm_med8h_s1.0"]
DOW_LOSS = ["loss10_fixed_0h", "loss30_fixed_0h", "loss50_fixed_0h", "loss30_lognorm_med4h_s0.5"]
MECH = [("bernoulli", "Random"), ("clustered_off12h", "Outage 12~h"), ("clustered_off48h", "Outage 48~h"),
        ("mnar_high_b0.5", "$\\beta=-0.5$"), ("mnar_high_b1.0", "$\\beta=-1.0$")]
SAME = 1e-12            # update rules "coincide": per-base means equal to this tolerance


# ----------------------------------------------------------------------------------------- formatting
def r3(x):
    s = f"{x:.3f}"
    return "0.000" if s == "-0.000" else s


def r2(x):
    return f"{x:.2f}"


def r1(x):
    return f"{x:.1f}"


def r0(x):
    s = f"{x:.0f}"
    return "0" if s == "-0" else s


def fx(x):
    """Three decimals; one decimal from |x| = 1 on (the diverging bias updates)."""
    return r3(x) if abs(x) < 1 else r1(x)


def m3(x):
    return f"${fx(x)}$" if x >= 0 else f"$-{fx(-x)}$"


def d3(x):
    """Signed, three decimals; a negative difference that rounds to zero keeps its sign."""
    if abs(x) < 1e-12:
        raise SystemExit(f"exact zero in a signed cell: {x!r}")
    return f"${'-' if x < 0 else '+'}{abs(x):.3f}$"


def rng(a, b):
    return f"{{\\scriptsize[{d3(a)}, {d3(b)}]}}"


def plain(tex):
    """A LaTeX cell as plain text, for the CSV files."""
    for a, b in (("$", ""), ("\\%", "%"), ("~", " "), ("\\sigma", "sigma"), ("\\beta", "beta"), ("{\\scriptsize", ""),
                 ("]}", "]"), ("^{a}", "")):
        tex = tex.replace(a, b)
    return tex.strip()


def v10(x):
    return f"{x:.10f}" if isinstance(x, (float, np.floating)) else str(x)


# ----------------------------------------------------------------------------------------- data
def timing(path):
    """(param, cond) -> {variant: mean R^2 over bases, 'by_base': {variant: Series}, persistence, ...}."""
    d = pd.read_csv(path)
    out = {}
    for (p, c), g in d.groupby(["param", "cond"], sort=False):
        rec = {"by_base": {}}
        for v, gv in g.groupby("variant", sort=False):
            s = gv.set_index("base").r2.sort_index()
            rec[v], rec["by_base"][v] = float(s.mean()), s
        nw = g[g.variant == "newest"]
        rec["persistence"] = float(nw.persistence_r2.mean())
        rec["out_of_order"] = float(nw.out_of_order.mean())
        rec["age_mean_h"] = float(nw.age_mean_h.mean())
        rec["band"] = float(nw.r2.max() - nw.r2.min())
        rec["margin"] = rec["newest"] - rec["persistence"]
        rec["n_bases"] = int(nw.base.nunique())
        rec["n_rows"] = int(nw.n_rows.iloc[0])
        out[(float(p), c)] = rec
    return out, d


def same_rule(rec, v):
    """True when update rule v gives the same per-base means as Algorithm 1 (the rules coincide)."""
    a, b = rec["by_base"][v], rec["by_base"]["newest"]
    return bool((a - b).abs().max() < SAME)


class Cells:
    """Collects the cells of one table: CSV rows and LaTeX rows."""

    def __init__(self):
        self.rows = []

    def add(self, panel, row, column, key, value, printed):
        self.rows.append(dict(panel=panel, row=plain(row), column=plain(column), key=key,
                              value=v10(value), printed=plain(printed)))

    def write(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["panel", "row", "column", "key", "value", "printed"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)


def write_tex(path, body):
    with open(path, "w") as f:
        f.write("% generated by analysis/delay/make_delay_tables.py from analysis/delay/inputs\n" + body)


# ----------------------------------------------------------------------------------------- tab:supp_turnaround_dow
DOW_ROWS = ([("fixed_0h", "0 and 1~h (main text, $D=1$)")]
            + [(c, c.split("_")[1][:-1] + "~h") for c in FIXED[2:]]
            + [(c, "Log-normal, {}~h, $\\sigma={}$".format(c[11:-6], c[-3:])) for c in DOW_LOGN]
            + [("loss10_fixed_0h", "10\\% lost"), ("loss30_fixed_0h", "30\\% lost"), ("loss50_fixed_0h", "50\\% lost"),
               ("loss30_lognorm_med4h_s0.5", "30\\% lost, log-normal 4~h, $\\sigma=0.5$")])


def table_dow(DA, cells):
    lines = []
    for c, lab in DOW_ROWS:
        r = DA[(1.0, c)]
        out = [lab, m3(r["newest"])]
        cells.add("", lab, "Algorithm 1", f"{c}/newest", r["newest"], out[-1])
        for v, col in (("arrival", "Arrival"), ("sampled", "Sampling")):
            if same_rule(r, v):
                out.append("$=$")
                cells.add("", lab, col, f"{c}/{v}", "=", "=")
            else:
                out.append(m3(r[v]))
                cells.add("", lab, col, f"{c}/{v}", r[v], out[-1])
        for k, col, f in (("band", "Band", m3), ("persistence", "Persistence", m3), ("margin", "Margin", m3)):
            out.append(f(r[k]))
            cells.add("", lab, col, f"{c}/{k}", r[k], out[-1])
        out.append(f"${r0(100 * r['out_of_order'])}$")
        cells.add("", lab, "Out of order (%)", f"{c}/out_of_order", 100 * r["out_of_order"], out[-1])
        out.append(f"${r1(r['age_mean_h'])}$")
        cells.add("", lab, "Age (h)", f"{c}/age_mean_h", r["age_mean_h"], out[-1])
        lines.append(" & ".join(out) + " \\\\")
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l ccc cccc c@{}}\n\\toprule\n"
            " & \\multicolumn{3}{c}{Mean $R^{2}$} & & & & & \\\\\n\\cmidrule(lr){2-4}\n"
            "Turnaround or loss & Algorithm~1 & Arrival & Sampling & Band & Persistence & Margin & Out of order (\\%) & "
            "Age (h) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n")


# ----------------------------------------------------------------------------------------- tab:supp_turnaround_fcc
def table_fcc(FA, cells):
    def panel(name, key):
        out = []
        for p in LEVELS:
            row = [m3(FA[(p, c)][key]) for c in FIXED]
            for c, s in zip(FIXED, row):
                cells.add(name, f"{r0(p)}%", c.split("_")[1], f"{r0(p)}/{c}/{key}", FA[(p, c)][key], s)
            out.append(f"{r0(p)}\\% & " + " & ".join(row) + " \\\\")
        return "\n".join(out)

    ccols = ["Median 1 h, sigma=0.5", "Median 1 h, sigma=1.0", "Median 2 h, sigma=0.5", "Median 2 h, sigma=1.0",
             "Median 4 h, sigma=0.5", "Median 4 h, sigma=1.0", "Lost 10%, 0 h", "Lost 30%, 0 h", "Lost 50%, 0 h",
             "30% lost, 2 h, sigma=0.5"]
    pc = []
    for p in LEVELS:
        row = [m3(FA[(p, c)]["newest"]) for c in FCC_EXTRA]
        for c, col, s in zip(FCC_EXTRA, ccols, row):
            cells.add("C", f"{r0(p)}%", col, f"{r0(p)}/{c}/newest", FA[(p, c)]["newest"], s)
        pc.append(f"{r0(p)}\\% & " + " & ".join(row) + " \\\\")
    pd_ = []
    for p in (1.0, 10.0):
        for v, name in (("arrival", "arrival order"), ("sampled", "sampling order")):
            row = []
            for c, col in zip(FCC_EXTRA, ccols):
                r = FA[(p, c)]
                if same_rule(r, v):
                    row.append("$=$")
                    cells.add("D", f"{r0(p)}%, {name}", col, f"{r0(p)}/{c}/{v}", "=", "=")
                else:
                    row.append(m3(r[v]))
                    cells.add("D", f"{r0(p)}%, {name}", col, f"{r0(p)}/{c}/{v}", r[v], row[-1])
            pd_.append(f"{r0(p)}\\%, {name} & " + " & ".join(row) + " \\\\")
    # under every fixed turnaround the three rules coincide on FCC
    for p in LEVELS:
        for c in FIXED:
            assert same_rule(FA[(p, c)], "arrival") and same_rule(FA[(p, c)], "sampled"), (p, c)
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l ccccccc@{}}\n\\toprule\n"
            "Retention & 0~h & 1~h & 2~h & 4~h & 8~h & 12~h & 24~h \\\\\n\\midrule\n"
            "\\multicolumn{8}{l}{\\textit{A. Algorithm~1, fixed turnaround}} \\\\\n" + panel("A", "newest") + "\n"
            "\\midrule\n\\multicolumn{8}{l}{\\textit{B. Persistence, fixed turnaround}} \\\\\n"
            + panel("B", "persistence") + "\n\\bottomrule\n\\end{tabular*}\n\n\\vspace{6pt}\n"
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l cccccc ccc c@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{Median 1~h} & \\multicolumn{2}{c}{Median 2~h} & \\multicolumn{2}{c}{Median 4~h} & "
            "\\multicolumn{3}{c}{Lost, 0~h} & 30\\% lost, \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\n"
            "Retention & $\\sigma=0.5$ & $\\sigma=1.0$ & $\\sigma=0.5$ & $\\sigma=1.0$ & $\\sigma=0.5$ & $\\sigma=1.0$ & "
            "10\\% & 30\\% & 50\\% & 2~h, $\\sigma=0.5$ \\\\\n\\midrule\n"
            "\\multicolumn{11}{l}{\\textit{C. Algorithm~1, log-normal turnaround and lost results}} \\\\\n"
            + "\n".join(pc) + "\n\\midrule\n"
            "\\multicolumn{11}{l}{\\textit{D. Other update rules (Table~\\ref{tab:supp_turnaround_dow})}} \\\\\n"
            + "\n".join(pd_) + "\n\\bottomrule\n\\end{tabular*}\n")


# ----------------------------------------------------------------------------------------- tab:supp_delay_correctors
COR = [("newest", "Algorithm 1"), ("closedloop_k1", "GS 12"), ("gs17_minmax", "GS 17, training bounds"),
       ("gs17_q05_95", "GS 17, 5-95% bounds"), ("kalman_ou", "Kalman"), ("decay_newest", "Age-decayed EMA")]


def gs12_onset(FA, p):
    hit = [c for c in FIXED if FA[(p, c)]["closedloop_k1"] < 0]
    return int(hit[0].split("_")[1][:-1]) if hit else None


def table_correctors(DA, FA, cells):
    rows = ([("fixed_0h", "0~h$^{a}$")] + [(c, lab) for c, lab in DOW_ROWS[1:6]]
            + [("interval_D2", "$D=2$ intervals"), ("interval_D3", "$D=3$ intervals")] + DOW_ROWS[6:])
    la = []
    for c, lab in rows:
        r = DA[(1.0, c)]
        out = []
        for v, col in COR:
            out.append(m3(r[v]))
            cells.add("A", lab, col, f"{c}/{v}", r[v], out[-1])
        la.append(lab + " & " + " & ".join(out) + " \\\\")
    conds = sorted({c for p, c in FA})
    lb = []
    for p in LEVELS:
        def diffs(a, b):
            return [FA[(p, c)][a] - FA[(p, c)][b] for c in conds]
        k1, de, dk = diffs("kalman_ou", "newest"), diffs("decay_newest", "newest"), diffs("decay_newest", "kalman_ou")
        g1, g2 = max(diffs("gs17_minmax", "newest")), max(diffs("gs17_q05_95", "newest"))
        on = gs12_onset(FA, p)
        out = [rng(min(k1), max(k1)), rng(min(de), max(de)), rng(min(dk), max(dk)), d3(g1), d3(g2),
               str(on) if on is not None else "--"]
        lab = f"{r0(p)}%"
        for (col, lo_hi), s in zip((("Kalman - Alg. 1", (min(k1), max(k1))), ("Age-decayed EMA - Alg. 1", (min(de), max(de))),
                                    ("Age-decayed EMA - Kalman", (min(dk), max(dk)))), out[:3]):
            cells.add("B", lab, col + ", min", f"{r0(p)}/{col}/min", lo_hi[0], plain(s).strip("[]").split(", ")[0])
            cells.add("B", lab, col + ", max", f"{r0(p)}/{col}/max", lo_hi[1], plain(s).strip("[]").split(", ")[1])
        cells.add("B", lab, "GS 17 - Alg. 1, maximum, training bounds", f"{r0(p)}/gs17_minmax-newest/max", g1, out[3])
        cells.add("B", lab, "GS 17 - Alg. 1, maximum, 5-95% bounds", f"{r0(p)}/gs17_q05_95-newest/max", g2, out[4])
        cells.add("B", lab, "GS 12 < 0 from (h)", f"{r0(p)}/closedloop_k1/onset_h", on if on is not None else "", out[5])
        lb.append(f"{r0(p)}\\% & " + " & ".join(out) + " \\\\")
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l cccccc@{}}\n\\toprule\n"
            " & & & \\multicolumn{2}{c}{GS~17 bounds} & & \\\\\n\\cmidrule(lr){4-5}\n"
            "Turnaround or loss & Algorithm~1 & GS~12 & Training & 5--95\\% & Kalman & Age-decayed EMA \\\\\n\\midrule\n"
            "\\multicolumn{7}{l}{\\textit{A. Dow, mean deployed $R^{2}$}} \\\\\n" + "\n".join(la)
            + "\n\\bottomrule\n\\end{tabular*}\n\n\\vspace{6pt}\n"
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l ccc cc c@{}}\n\\toprule\n"
            " & Kalman & Age-decayed EMA & Age-decayed EMA & \\multicolumn{2}{c}{GS~17 $-$ Alg.~1, maximum} & GS~12 $<0$ \\\\\n"
            "\\cmidrule(lr){5-6}\nRetention & $-$ Alg.~1 & $-$ Alg.~1 & $-$ Kalman & Training & 5--95\\% & from (h) \\\\\n"
            "\\midrule\n\\multicolumn{7}{l}{\\textit{B. FCC, paired differences over 17 timing conditions}} \\\\\n"
            + "\n".join(lb) + "\n\\bottomrule\n\\end{tabular*}\n")


# ----------------------------------------------------------------------------------------- tab:supp_missing
def missing(path):
    """(arm, mechanism, param) -> means over bases; arm B's random-mask row from arm A's cells of its bases."""
    d = pd.read_csv(path)
    out = {}
    for (arm, mech, p), g in d.groupby(["arm", "mechanism", "param"], sort=False):
        out[(arm, mech, float(p))] = _mrec(g)
    for p in sorted({float(x) for x in d[d.arm == "B"].param}):
        bases = sorted(set(d[(d.arm == "B") & (d.param == p)].base))
        ref = d[(d.arm == "A") & (d.mechanism == "bernoulli") & (d.param == p) & d.base.isin(bases)]
        assert sorted(set(ref.base)) == bases
        out[("B", "bernoulli", p)] = _mrec(ref)
    return out


def _mrec(g):
    rec = {v: float(gv.r2.mean()) for v, gv in g.groupby("variant", sort=False)}
    a = g[g.variant == "arrival"]
    for k in ("persistence_r2", "base_r2", "realised_retention"):
        rec[k] = float(a[k].mean())
    rec["n_bases"] = int(a.base.nunique())
    return rec


def table_missing(MS, cells):
    la = []
    for p in LEVELS:
        out = []
        for key, colgrp in (("arrival", "Algorithm 1"), ("persistence_r2", "Persistence")):
            for mk, mlab in MECH:
                x = MS[("A", mk, p)][key]
                out.append(m3(x))
                cells.add("A", f"{r0(p)}%", f"{colgrp}, {mlab}", f"A/{mk}/{r0(p)}/{key}", x, out[-1])
        la.append(f"{r0(p)}\\% & " + " & ".join(out) + " \\\\")
    lb = []
    for p in (2.0, 10.0):
        for mk, mlab in MECH:
            r = MS[("B", mk, p)]
            rr = 100 * (MS[("A", "bernoulli", p)] if mk == "bernoulli" else r)["realised_retention"] / (p / 100)
            vals = [("Static base", r["base_r2"]), ("Algorithm 1", r["arrival"]), ("Kalman", r["kalman_ou"]),
                    ("Age-decayed EMA", r["decay_arrival"]), ("Persistence", r["persistence_r2"])]
            out = [m3(x) for _, x in vals] + [f"${r0(rr)}$"]
            for (col, x), s in zip(vals + [("Realised (%)", rr)], out):
                cells.add("B", f"{r0(p)}%, {mlab}", col, f"B/{mk}/{r0(p)}/{col}", x, s)
            lb.append(f"{r0(p)}\\% & {mlab} & " + " & ".join(out) + " \\\\")
    return ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l ccccc ccccc@{}}\n\\toprule\n"
            " & \\multicolumn{5}{c}{Algorithm~1} & \\multicolumn{5}{c}{Persistence} \\\\\n"
            "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
            " & & \\multicolumn{2}{c}{Outage} & \\multicolumn{2}{c}{Level-dependent} & & \\multicolumn{2}{c}{Outage} & "
            "\\multicolumn{2}{c}{Level-dependent} \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
            "Retention & Random & 12~h & 48~h & $\\beta=-0.5$ & $\\beta=-1.0$ & Random & 12~h & 48~h & $\\beta=-0.5$ & "
            "$\\beta=-1.0$ \\\\\n\\midrule\n\\multicolumn{11}{l}{\\textit{A. Feedback mask only}} \\\\\n" + "\n".join(la)
            + "\n\\bottomrule\n\\end{tabular*}\n\n\\vspace{6pt}\n"
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll cccccc@{}}\n\\toprule\n"
            "Retention & Mask & Static base & Algorithm~1 & Kalman & Age-decayed EMA & Persistence & Realised (\\%) \\\\\n"
            "\\midrule\n\\multicolumn{8}{l}{\\textit{B. Training labels and feedback drawn by the same mechanism}} \\\\\n"
            + "\n".join(lb) + "\n\\bottomrule\n\\end{tabular*}\n")


# ----------------------------------------------------------------------------------------- assay gaps
def assay_gaps(manifest):
    """Intervals between consecutive scored assays (the model set), from the recovered assay times.
    The manifest gives the times to the second; intervals of 400 h or more are shutdowns."""
    m = pd.read_csv(manifest)
    rows, gaps = [], {}
    for split in ("train", "val"):
        s = m[(m.split == split) & m.in_model_set.astype(bool)]
        t = pd.to_datetime(s.assay_time)
        assert t.is_monotonic_increasing
        g = np.diff((t - t.iloc[0]).dt.total_seconds().to_numpy() / 3600.0)
        brk = g[g >= 400]
        g = g[g < 400]
        gaps[split] = (len(s), g, brk)
        rec = {"split": split, "n_assays": len(s), "n_intervals": len(g),
               "shutdowns_h": ";".join(r1(x) for x in brk), "mean_h": g.mean(), "min_h": g.min()}
        for q in (5, 10, 25, 50, 75, 90, 95, 100):
            rec[f"q{q:02d}_h"] = float(np.percentile(g, q))
        for dh in (1, 1.5, 2, 3, 4, 6, 8, 12, 24):
            rec[f"share_below_{dh:g}h"] = float(np.mean(g < dh))
        rows.append(rec)
    return rows, gaps


# ----------------------------------------------------------------------------------------- text values
def text_values(DA, FA, MS, gaps):
    V = []

    def put(key, printed, value, what):
        V.append(dict(key=key, printed=printed, value=v10(value), definition=what))

    d = lambda c, k="newest": DA[(1.0, c)][k]
    f = lambda p, c, k="newest": FA[(p, c)][k]
    n_val, g_val, _ = gaps["val"]
    _, _, brk_tr = gaps["train"]
    # --- Dow schedule
    put("dow_scored_gap_min_h", r1(g_val.min()), g_val.min(), "shortest interval between scored Dow validation assays (h)")
    put("dow_scored_gap_median_h", r1(np.median(g_val)), float(np.median(g_val)), "median interval between scored validation assays (h)")
    put("dow_scored_gap_mean_h", r1(g_val.mean()), g_val.mean(), "mean interval between scored validation assays (h)")
    put("dow_scored_gap_max_h", r0(g_val.max()), g_val.max(), "longest interval between scored validation assays (h)")
    short = int(np.sum(g_val < 4))
    put("dow_assays_prev_gap_below_4h_pct", r1(100 * short / n_val), 100 * short / n_val,
        f"share of the {n_val} scored assays drawn less than 4 h after the previous one ({short} assays, %)")
    put("dow_train_shutdown_h", r0(brk_tr[0]), float(brk_tr[0]), "training interval not counted as a sampling interval (h)")
    # --- Dow turnaround (ten bases)
    for k in ("fixed_1h", "interval_D1"):
        for v in ("newest", "arrival", "sampled", "closedloop_k1", "kalman_ou", "decay_newest"):
            assert (DA[(1.0, k)]["by_base"][v] - DA[(1.0, "fixed_0h")]["by_base"][v]).abs().max() < SAME, (k, v)
    put("dow_turnaround_up_to_1h_unchanged", "yes", 1,
        "every base gives the same R^2 at 0 h, 1 h and D=1 under every rule except GS 17 (scored assays >= 1 h apart)")
    for h in (0, 24):
        put(f"dow_alg1_{h}h", r3(d(f"fixed_{h}h")), d(f"fixed_{h}h"), f"Algorithm 1, mean deployed R^2, fixed {h} h turnaround")
    put("dow_persistence_0h", r3(d("fixed_0h", "persistence")), d("fixed_0h", "persistence"), "persistence R^2, 0 h")
    put("dow_persistence_24h", r3(d("fixed_24h", "persistence")), d("fixed_24h", "persistence"), "persistence R^2, 24 h")
    put("dow_margin_0h", r3(d("fixed_0h", "margin")), d("fixed_0h", "margin"), "Algorithm 1 minus persistence, 0 h")
    put("dow_margin_24h", r3(d("fixed_24h", "margin")), d("fixed_24h", "margin"), "Algorithm 1 minus persistence, 24 h")
    longer = all(d(c, "margin") > d("fixed_0h", "margin") + 0.02 for c in ("fixed_4h", "fixed_8h", "fixed_12h", "fixed_24h"))
    put("dow_persistence_loses_more_from_4h", "yes" if longer else "no", int(longer),
        "margin over persistence at 4, 8, 12 and 24 h exceeds the 0 h margin by more than 0.02")
    ln = max(abs(d(c) - d("fixed_" + c[11:-6] + "h")) for c in DOW_LOGN)
    put("dow_lognormal_vs_fixed_max_abs", "0.02" if ln <= 0.02 else r2(ln), ln,
        "largest |log-normal minus fixed turnaround of the same median| (printed as a bound)")
    put("dow_lost10", r3(d("loss10_fixed_0h")), d("loss10_fixed_0h"), "Algorithm 1, 10% of results lost at random")
    put("dow_lost50", r3(d("loss50_fixed_0h")), d("loss50_fixed_0h"), "Algorithm 1, 50% of results lost at random")
    nr = max(d(c) - d(c, "arrival") for (_, c) in DA)
    put("dow_newest_minus_arrival_max", r3(nr), nr, "largest gain of the newest-sample rule over one update per result in order of arrival")
    # --- variable-delay bias updates, Dow
    assert d("fixed_0h", "closedloop_k1") > 0 > d("fixed_8h", "closedloop_k1"), "GS 12 not unstable once results overlap"
    for c, tag in (("fixed_1h", "1h"), ("interval_D1", "D1")):
        put(f"dow_gs17_training_{tag}", r3(d(c, "gs17_minmax")), d(c, "gs17_minmax"), f"GS 17 with training bounds at {tag}")
        put(f"dow_gs17_pct_{tag}", r3(d(c, "gs17_q05_95")), d(c, "gs17_q05_95"), f"GS 17 with 5-95% bounds at {tag}")
    kall = all(DA[k]["kalman_ou"] > DA[k]["newest"] for k in DA)
    put("dow_kalman_ahead_every_condition", "yes" if kall else "no", int(kall), "Kalman above Algorithm 1 in every Dow timing condition")
    for h in (0, 24):
        k = d(f"fixed_{h}h", "kalman_ou") - d(f"fixed_{h}h")
        put(f"dow_kalman_minus_alg1_{h}h", r3(k), k, f"Kalman minus Algorithm 1, {h} h (the range over fixed turnarounds 0-24 h)")
    kf = [d(c, "kalman_ou") - d(c) for c in FIXED]
    assert r3(min(kf)) == r3(kf[0]) and r3(max(kf)) == r3(kf[-1]), "Kalman minus Algorithm 1 outside its 0 h to 24 h range"
    # --- FCC turnaround (nine classical bases)
    mono = all(all(b >= a for a, b in zip(ms, ms[1:])) for ms in ([f(p, c, "margin") for c in FIXED] for p in LEVELS))
    put("fcc_margin_grows_with_turnaround", "yes" if mono else "no", int(mono),
        "margin over persistence does not decrease from 0 h to 24 h at any retention level")
    lev = max(abs(f(p, "fixed_0h", "margin")) for p in LEVELS if p >= 20)
    put("fcc_level_with_persistence_20_50pct", r3(lev), lev, "largest |Algorithm 1 minus persistence| at 0 h, 20-50% retention")
    conds = sorted({c for _, c in FA})
    rf = {p: max(f(p, c) - f(p, c, "arrival") for c in conds) for p in LEVELS}
    put("fcc_newest_minus_arrival_max", r3(max(rf.values())), max(rf.values()), "largest gain of the newest-sample rule over arrival order, any level")
    put("fcc_newest_minus_arrival_max_1pct", r3(rf[1.0]), rf[1.0], "the same at 1% retention")
    put("fcc_newest_minus_arrival_max_10pct", r3(rf[10.0]), rf[10.0], "the same at 10% retention")
    ALL = [(p, c) for p in LEVELS for c in conds]
    above = [(p, c, b) for p, c in ALL for b in ("gs17_minmax", "gs17_q05_95") if f(p, c, b) >= f(p, c)]
    put("fcc_gs17_not_below_alg1", ";".join(f"{r0(p)}% {c} {b}" for p, c, b in above), len(above),
        f"the conditions ({len(LEVELS)} retention levels x {len(conds)} timing conditions, two bound choices) in which "
        "GS 17 is not below Algorithm 1")
    # --- missingness (FCC, feedback mask only)
    al = lambda mech, p: MS[("A", mech, p)]["arrival"]
    mo = max(al("bernoulli", p) - al(m_, p) for m_ in ("clustered_off12h", "clustered_off48h") for p in LEVELS)
    ml = max(al("bernoulli", p) - al(m_, p) for m_ in ("mnar_high_b0.5", "mnar_high_b1.0") for p in LEVELS)
    put("fcc_missing_outage_max_loss", r3(mo), mo, "largest fall of Algorithm 1 under outages against the random mask (feedback only)")
    put("fcc_missing_level_max_loss", r3(ml), ml, "largest fall of Algorithm 1 under level-dependent sampling (feedback only)")
    rr = {k: 100 * MS[k]["realised_retention"] / (k[2] / 100) for k in MS if k[0] == "A"}
    put("fcc_missing_realised_retention_min_pct", r0(min(rr.values())), min(rr.values()), "realised retention, lowest, % of nominal")
    put("fcc_missing_realised_retention_max_pct", r0(max(rr.values())), max(rr.values()), "realised retention, highest, % of nominal")
    low = sorted(k for k, v in rr.items() if v < 90.5)
    put("fcc_missing_realised_retention_lowest_group", ";".join(f"{k[1]} {r0(k[2])}%" for k in low), len(low),
        "masks with realised retention below 90.5% of nominal")
    put("fcc_missing_realised_retention_lowest_min_pct", r0(min(rr[k] for k in low)), min(rr[k] for k in low), "lowest group, lowest (%)")
    put("fcc_missing_realised_retention_lowest_max_pct", r0(max(rr[k] for k in low)), max(rr[k] for k in low), "lowest group, highest (%)")
    l10 = f(1.0, "fixed_0h") - f(1.0, "loss10_fixed_0h")
    put("fcc_lost10_cost_1pct", r2(l10), l10, "cost of losing 10% of the results at random, 1% retention (about 0.01)")
    # --- design (counts of replicates and conditions in the inputs)
    put("dow_replicates_random_conditions", str(DA[(1.0, "lognorm_med2h_s0.5")]["n_rows"] // 3), DA[(1.0, "lognorm_med2h_s0.5")]["n_rows"] // 3,
        "replicates of each random Dow condition (rows per base / three seeds)")
    put("fcc_replicates_random_conditions", str(FA[(1.0, "lognorm_med1h_s0.5")]["n_rows"] // 3), FA[(1.0, "lognorm_med1h_s0.5")]["n_rows"] // 3,
        "replicates of each random FCC condition (rows per base / three masks)")
    put("dow_bases", str(DA[(1.0, "fixed_0h")]["n_bases"]), DA[(1.0, "fixed_0h")]["n_bases"], "Dow bases")
    put("fcc_bases", str(FA[(1.0, "fixed_0h")]["n_bases"]), FA[(1.0, "fixed_0h")]["n_bases"], "FCC bases")
    put("fcc_missing_refitted_bases", str(MS[("B", "mnar_high_b1.0", 2.0)]["n_bases"]), MS[("B", "mnar_high_b1.0", 2.0)]["n_bases"],
        "bases refitted on mechanism-drawn training labels (2% and 10% retention)")
    return V


# ----------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", default=os.path.join("analysis", "delay", "inputs"))
    ap.add_argument("--manifest", default=os.path.join("results", "recon", "manifest_release.csv"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    DA, _ = timing(os.path.join(a.inputs, "dow_turnaround_by_base.csv"))
    FA, _ = timing(os.path.join(a.inputs, "fcc_turnaround_by_base.csv"))
    MS = missing(os.path.join(a.inputs, "fcc_missing_by_base.csv"))
    assert all(r["n_bases"] == 10 for r in DA.values()) and all(r["n_bases"] == 9 for r in FA.values())
    assert sorted({p for p, _ in FA}) == LEVELS and len({c for _, c in FA}) == 17

    for name, build in (("supp_turnaround_dow", lambda c: table_dow(DA, c)),
                        ("supp_turnaround_fcc", lambda c: table_fcc(FA, c)),
                        ("supp_delay_correctors", lambda c: table_correctors(DA, FA, c)),
                        ("supp_missing", lambda c: table_missing(MS, c))):
        cells = Cells()
        write_tex(os.path.join(a.out, name + ".tex"), build(cells))
        cells.write(os.path.join(a.out, name + ".csv"))
        print(f"{name}: {len(cells.rows)} cells")

    gap_rows, gaps = assay_gaps(a.manifest)
    with open(os.path.join(a.out, "dow_assay_gaps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gap_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: v10(v) for k, v in r.items()} for r in gap_rows)
    V = text_values(DA, FA, MS, gaps)
    with open(os.path.join(a.out, "text_values.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "printed", "value", "definition"], lineterminator="\n")
        w.writeheader()
        w.writerows(V)
    print(f"text_values: {len(V)} values; dow_assay_gaps: {len(gap_rows)} rows")


if __name__ == "__main__":
    main()
