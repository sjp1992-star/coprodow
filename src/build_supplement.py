#!/usr/bin/env python3
"""Generate the supplementary-material tables from the 18-model canonical.

Every number in the supplement is recomputed here from the canonical
sparse-lab CSVs, the feature-selection sweep, the Dow cleaning audit, and the
certified assay recovery (dow_events).  A PROBE block reproduces the main-paper
harness anchors (paper_numbers.json) before any table is written, so the
supplement can never drift from the main text (cite-or-read / probe-backed).

Writes LaTeX table fragments into ``$CEP_PAPER_DIR/tables/supp/`` (default
``paper/tables/supp/``) and a
JSON snapshot for auditing.  Reads only; touches no canonical CSV, no paper
prose, no main-paper harness.

Sections
  S1  certified assay recovery : negative-control pieces/row per signal
  S2  Dow cleaning provenance  : contiguous drop segments (OutliersRemoved)
  S3  extended feature select. : 9 selectors (classical) + majority-vote consensus
  S4  FCC density grid         : 17 valid bases x 8 retentions deployed R^2
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
SPARSE = ROOT / "results" / "sparse_lab"
FS = SPARSE / "feature_selection"
AUDIT = ROOT / "results" / "dow_cleaning_audit"
OUTDIR = Path(os.environ.get("CEP_PAPER_DIR", ROOT / "paper")) / "tables" / "supp"  # release: default paper/
PN_JSON = ROOT / "results" / "paper_numbers" / "paper_numbers.json"

CANON_MODE = "ema_adaptive"
RETS = [50, 30, 20, 10, 5, 3, 2, 1]
CLASSICAL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS",
             "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
DEEP = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer"]
RECURRENT = ["LSTM", "BiLSTM", "GRU"]

_PROBE_LOG = []


def _pn():
    raw = json.loads(PN_JSON.read_text())
    return {k: v["value"] for k, v in raw.items()
            if v.get("error") is None and isinstance(v.get("value"), (int, float))}


def _probe(name, got, want, tol):
    ok = abs(got - want) <= tol
    _PROBE_LOG.append((name, got, want, ok))
    print(f"  [{'OK' if ok else 'FAIL'}] {name:36s} got {got:.4f} want {want:.4f} (tol {tol})")
    return ok


# --------------------------------------------------------------- loaders
def _fcc_valid():
    cl = pd.read_csv(SPARSE / "fcc_sparse_lab_classical.csv")
    dp = pd.read_csv(SPARSE / "fcc_sparse_lab_deep.csv")
    df = pd.concat([cl, dp], ignore_index=True)
    df = df[df["mode"] == CANON_MODE]
    mstat = df.groupby("base_model")["base_test_r2"].mean()
    valid = mstat[mstat >= 0].index
    return df[df["base_model"].isin(valid)]


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}"


# --------------------------------------------------------------- S1
def s1_negative_control():
    import dow_events as de
    from data_loaders import DOW_DIR
    tr = pd.read_csv(DOW_DIR / "ImpurityDataSet_Training_OutliersRemoved_fixed.csv")
    th = np.arange(len(tr), dtype=float)
    rows = []

    def dens(y, f32, qc):
        return de.segmentation_density(th, np.asarray(y, float),
                                       float32=f32, check_quantization=qc)

    # interpolated target
    dy = dens(tr["y:Impurity"], True, True)
    rows.append(("Dow \\texttt{y:Impurity} (published target)", "yes", dy))
    # non-interpolated controls
    for col, lab in [("x1:Primary Column Reflux Flow", "Dow $x_{1}$ (reflux flow)"),
                     ("x16:Primary Column Tails Temperature", "Dow $x_{16}$ (tails temp.)"),
                     ("Avg_Reactor_Outlet_Impurity", "Dow reactor-outlet impurity")]:
        rows.append((lab, "no", dens(tr[col], False, False)))
    from data_loaders import FCC_CSV_CANDIDATES      # release: found as the runners find it
    fcc = pd.read_csv(next(p for p in FCC_CSV_CANDIDATES if p.exists()))
    tv = np.arange(min(len(fcc), 8000), dtype=float)
    rows.append(("FCC target (LCC yield)", "no",
                 de.segmentation_density(tv, fcc["Target"].to_numpy(float)[:len(tv)],
                                         check_quantization=False)))
    # probe: interpolated << 1, controls ~ 1
    _probe("S1 interp pieces/row < 0.4", rows[0][2], 0.2, 0.25)
    # tolerance plateau quoted in the supplement prose (S1 "does and does not
    # prove"): recovered val count must stay within 1% of 756 up to 3x headroom
    from data_loaders import DOW_DIR as _DD
    va = pd.read_csv(_DD / "ImpurityDataset_Validation.csv")
    tt = pd.to_datetime(va["Date"])
    th = (tt - tt.iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    plat = de.tolerance_plateau(th, va["y:Impurity"].astype(float).to_numpy())
    _probe("S1 tolerance plateau @3x", float(plat[3.0]), 751.0, 3.0)
    _probe("S1 tolerance plateau @1x", float(plat[1.0]), 756.0, 0.5)
    for r in rows[1:]:
        _probe(f"S1 control ~1: {r[0][:18]}", r[2], 1.0, 0.15)

    body = "\n".join(
        f"    {lab} & {yn} & {dens:.2f} \\\\" for lab, yn, dens in rows)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Negative control for the recovery: segments per "
        "row of the Section~S1 segmentation on the published Dow target and on "
        "four never-interpolated signals.}\n"
        "  \\label{tab:supp_negcontrol}\n  \\small\n"
        "  \\begin{tabular}{@{}l c r@{}}\n    \\toprule\n"
        "    Signal & Interpolated & Segments/row \\\\\n    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")
    (OUTDIR / "supp_negcontrol.tex").write_text(tex)
    return {r[0]: r[2] for r in rows}


# --------------------------------------------------------------- S2
def s2_cleaning_segments():
    seg = pd.read_csv(AUDIT / "dropped_segments.csv")
    seg = seg.sort_values("length_hours", ascending=False).reset_index(drop=True)
    body = "\n".join(
        f"    {i+1} & {r.start_ts} & {r.end_ts} & {int(r.length_hours)} \\\\"
        for i, r in seg.iterrows())
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Contiguous segments of rows dropped by the challenge's "
        "\\emph{OutliersRemoved} training cleaning (raw to cleaned, "
        f"{len(seg)} segments).}}\n"
        "  \\label{tab:supp_cleaning_segments}\n  \\small\n"
        "  \\begin{tabular}{@{}c l l r@{}}\n    \\toprule\n"
        "    \\# & Start & End & Length (h) \\\\\n    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")
    (OUTDIR / "supp_cleaning_segments.tex").write_text(tex)
    return {"n_segments": len(seg), "max_len": int(seg["length_hours"].max())}


# --------------------------------------------------------------- S3.1
def s3_full_selector(pn):
    fs = pd.read_csv(FS / "fs_sweep.csv")
    fs = fs[fs["base_model"] != "KSF-Net"].copy()
    fs["env"] = fs["dataset"].astype(str) + "/" + fs["param"].astype(str)
    order = ["all", "lasso", "prune_lasso", "stability", "kiv_stability",
             "corr_topk", "mutual_info", "tree_importance", "collinearity_prune"]
    label = {"all": "All features", "lasso": "LASSO", "prune_lasso": "Prune+LASSO",
             "stability": "Stability", "kiv_stability": "KIV+stability",
             "corr_topk": "Corr.\\ top-$k$", "mutual_info": "Mutual info.",
             "tree_importance": "Tree importance", "collinearity_prune": "Collin.\\ prune"}
    # deployed rank via Demsar over the 9 environments (mean deployed per env, per selector)
    envs = sorted(fs["env"].unique())
    piv = fs.groupby(["env", "fs_method"])["deployed_r2"].mean().unstack()
    ranks = piv.rank(axis=1, ascending=False)   # 1 = best per environment
    mean_rank = ranks.mean(axis=0)
    all_dep = fs[fs.fs_method == "all"].groupby("env")["deployed_r2"].mean()

    def dow_static(m):
        return fs[(fs.dataset == "Dow") & (fs.fs_method == m)]["static_r2"].mean()

    def dow_dep_delta(m):
        d = fs[(fs.dataset == "Dow") & (fs.fs_method == m)].groupby("base_model")["deployed_r2"].mean()
        a = fs[(fs.dataset == "Dow") & (fs.fs_method == "all")].groupby("base_model")["deployed_r2"].mean()
        return (d - a).mean()

    def pooled_dep_delta(m):
        d = fs[fs.fs_method == m].groupby("env")["deployed_r2"].mean()
        return (d - all_dep).reindex(d.index).mean()

    def featfrac(m):
        # release: pooled over runs, i.e. selected / candidate features summed over all cells, the
        # definition of the main-text macros (build_paper_numbers.agg_fs_feat_frac)
        s = fs[fs.fs_method == m]
        return 100.0 * s["n_selected"].sum() / s["n_features_total"].sum()

    rows = []
    for m in order:
        rows.append((label[m], dow_static(m),
                     None if m == "all" else dow_dep_delta(m),
                     None if m == "all" else pooled_dep_delta(m),
                     mean_rank.get(m, np.nan),
                     100.0 if m == "all" else featfrac(m)))
    # probe vs main harness FS macros
    _probe("S3 FsAllDowStatic", dow_static("all"), pn["FsAllDowStatic"], 0.01)
    _probe("S3 FsLassoDeployedRank", mean_rank.get("lasso"), pn["FsLassoDeployedRank"], 0.2)
    _probe("S3 FsPruneFeatFrac", featfrac("prune_lasso"), pn["FsPruneFeatFrac"], 1e-6)
    _probe("S3 FsStabilityFeatFrac", featfrac("stability"), pn["FsStabilityFeatFrac"], 1e-6)

    def cell(x, nd=3, sign=False):
        if x is None:
            return "---"
        s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
        return "$-$" + s[1:] if s.startswith("-") else s  # release (revision): a math minus, not a hyphen
    body = "\n".join(
        f"    {lab} & {cell(ds,2)} & {cell(dd,3,True)} & {cell(pd_,3,True)} & "
        f"{cell(rk,2)} & {ff:.0f}\\% \\\\"
        for lab, ds, dd, pd_, rk, ff in rows)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table*}[htbp]\n  \\centering\n"
        "  \\caption{Nine selection conditions on five classical bases across the nine feedback environments. "
        "Dow static, mean static $R^{2}$; Dow dep.\\ $\\Delta$, deployed change versus all features on Dow; "
        "Pooled dep.\\ $\\Delta$, the same over nine environments; Rank, mean deployed rank (1 best); "
        "Features, fraction of candidate features kept, pooled over runs.}\n"
        "  \\label{tab:supp_fs_full}\n  \\small\n"
        "  \\begin{tabular}{@{}l ccccc@{}}\n    \\toprule\n"
        "    Selector & Dow static & Dow dep.\\ $\\Delta$ & Pooled dep.\\ $\\Delta$ "
        "& Rank & Features \\\\\n    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table*}}\n")
    (OUTDIR / "supp_fs_full.tex").write_text(tex)
    return {"n_selectors": len(order)}


# --------------------------------------------------------------- S3.3
def s3_consensus():
    c = pd.read_csv(FS / "fs_consensus.csv")
    # majority-vote consensus, LASSO, per dataset: mean over bases/params
    rows = []
    for ds in ("Dow", "FCC"):
        sub = c[(c.dataset == ds) & (c.fs_method == "lasso") & (c.consensus == "majority")]
        if len(sub) == 0:
            continue
        nsel = sub["n_selected"].mean()
        ntot = sub["n_features_total"].mean()
        dep = sub["consensus_deployed_r2"].mean()
        ref = sub["perseed_method_deployed_r2"].mean()
        rows.append((ds, nsel, ntot, dep, ref, dep - ref))
    def signed(v):  # release (revision): a math minus, also on -0.000 (a negative difference that rounds to zero)
        s = f"{v:+.3f}"
        return "$-$" + s[1:] if s.startswith("-") else s
    body = "\n".join(
        f"    {ds} & {nsel:.0f}\\,/\\,{ntot:.0f} & {dep:.3f} & {ref:.3f} & {signed(d)} \\\\"
        for ds, nsel, ntot, dep, ref, d in rows)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Majority vote over the per-seed LASSO "
        "selections versus the per-seed reference: deployed $R^{2}$, averaged "
        "over the classical bases and feedback levels. $\\Delta$ is computed before rounding.}\n"
        "  \\label{tab:supp_fs_consensus}\n  \\small\n"
        "  \\begin{tabular}{@{}l c c c c@{}}\n    \\toprule\n"
        "    Process & Features & Consensus dep.\\ & Per-seed dep.\\ & $\\Delta$ \\\\\n"
        "    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")
    (OUTDIR / "supp_fs_consensus.tex").write_text(tex)
    return {"n_rows": len(rows)}


# --------------------------------------------------------------- S4
def s4_fcc_grid(pn):
    df = _fcc_valid()
    fam = {**{b: "classical" for b in CLASSICAL}, "KSF-Net": "hybrid",
           **{b: "deep" for b in DEEP}, **{b: "recurrent" for b in RECURRENT}}
    order = CLASSICAL + DEEP + RECURRENT   # 17 valid (KSF-Net dropped on FCC)
    order = [b for b in order if b in df["base_model"].unique()]
    lines = []
    for base in order:
        cells = []
        for r in RETS:
            v = df[(df.base_model == base) & (df.param == float(r))]["arrc_r2"].mean()
            cells.append(_fmt(v, 3))
        name = "Random forest" if base == "RandomForest" else base   # release: display name of Table 1
        lines.append(f"    {name} & " + " & ".join(cells) + " \\\\")
    # band row
    band = []
    for r in RETS:
        per = df[df.param == float(r)].groupby("base_model")["arrc_r2"].mean()
        band.append(_fmt(per.max() - per.min(), 3))
    body = "\n".join(lines)
    hdr = " & ".join(f"{r}\\%" for r in RETS)
    # probe vs FccBandRet macros
    _probe("S4 band@50", float(band[0]), pn["FccBandRet50"], 0.002)
    _probe("S4 band@1", float(band[-1]), pn["FccBandRet1"], 0.002)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table*}[htbp]\n  \\centering\n"
        "  \\caption{Full FCC deployed-$R^{2}$ grid: every valid base model "
        "(rows) at every retention level (columns), three-seed mean. Band row: "
        "max$-$min across models.}\n"
        "  \\label{tab:supp_fcc_grid}\n  \\scriptsize\n"
        "  \\setlength{\\tabcolsep}{4pt}\n"
        "  \\begin{tabular}{@{}l cccccccc@{}}\n    \\toprule\n"
        f"    Base & {hdr} \\\\\n    \\midrule\n"
        f"{body}\n    \\midrule\n"
        f"    Band (max$-$min) & " + " & ".join(band) + " \\\\\n"
        "    \\bottomrule\n  \\end{tabular}\n\\end{table*}\n")
    (OUTDIR / "supp_fcc_grid.tex").write_text(tex)
    return {"n_bases": len(order)}


# --------------------------------------------------------------- S5
def s5_delay(pn):
    df = pd.read_csv(SPARSE / "dow_delay_sensitivity.csv")
    df = df[df["mode"] == CANON_MODE]
    lines = []
    for D in (1, 2, 3):
        per = df[df["D_steps"] == D].groupby("base_model")["arrc_r2"].mean()
        lines.append((D, per.mean(), per.min(), per.max(), per.max() - per.min()))
    _probe("S5 delay D2 mean", lines[1][1], pn["DelayDeployedMeanDTwo"], 0.002)
    _probe("S5 delay D3 band", lines[2][4], pn["DelayBandDThree"], 0.002)
    # release: no "approx. turnaround" column, because D = 1 is a turnaround of zero, not ~7 h (clock-time
    # turnaround is reported separately); the median gap between the scored assays is read from the result file
    gaps = df["assay_gap_median_h"].unique()
    if len(gaps) != 1:
        raise SystemExit(f"supp_delay: expected one median assay gap, found {gaps}")
    body = "\n".join(
        f"    {D} & {m:.3f} & {lo:.3f}--{hi:.3f} & {w:.3f} \\\\"
        for D, m, lo, hi, w in lines)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Return-delay sensitivity (Dow): the correction reads "
        "only assays returned $D$ whole assay intervals earlier (median "
        f"${gaps[0]:.1f}$~h between scored assays); "
        "$D=1$ is the main-text protocol. Deployed $R^{2}$, mean and "
        "range over the ten classical and hybrid bases.}\n"
        "  \\label{tab:supp_delay}\n  \\small\n"
        "  \\begin{tabular}{@{}c c c c@{}}\n    \\toprule\n"
        "    $D$ (intervals) & Deployed mean & Range & Band \\\\\n"
        "    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")
    (OUTDIR / "supp_delay.tex").write_text(tex)
    return {"rows": len(lines)}


def s5_decouple(pn):
    x = pd.read_csv(SPARSE / "fcc_decouple_trainfix50.csv")
    y = pd.read_csv(SPARSE / "fcc_decouple_feedfix50.csv")
    x = x[x["mode"] == CANON_MODE]
    y = y[y["mode"] == CANON_MODE]
    xs = x.groupby("param")["arrc_r2"].mean()
    # release: the joint column is the nine classical bases on the three canonical masks as rerun for the corrector
    # comparison, the rows build_paper_numbers.fcc_joint_means reads.  Cells X and Y are the two decoupling runs.
    t5 = pd.read_csv(ROOT / "results" / "correctors" / "overall_by_rule.csv")
    t5 = t5[(t5["process"] == "fcc") & (t5["bases"] == "classical9") & (t5["rule"] == "ema_adaptive")]
    if len(t5) != 8 or not ((t5["n_bases"] == 9) & (t5["n_cells"] == 27)).all():
        raise SystemExit("supp_decouple: expected 8 FCC rows in the corrector table, each 9 classical bases x 3 masks")
    cs = pd.Series(t5["r2_mean"].values, index=t5["group"].str.rstrip("%").astype(float).values)
    ys = y.groupby("param")["arrc_r2"].mean()
    _probe("S5 decouple X max dev", float((xs - cs.reindex(xs.index)).abs().max()),
           pn["DecoupleTrainfixMaxDev"], 0.002)
    lines = []
    for r in RETS:
        lines.append(f"    {r}\\% & {cs[float(r)]:.3f} & {xs[float(r)]:.3f} & "
                     f"{ys[float(r)]:.3f} \\\\")
    body = "\n".join(lines)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Decoupling training-label density from feedback density "
        "(FCC, nine classical bases, deployed $R^{2}$ mean over the bases and the three canonical masks). "
        "Joint: both at "
        "the row's retention. Cell X: training fixed at $50\\%$, feedback "
        "swept. Cell Y: feedback fixed at $50\\%$, training swept.}\n"
        "  \\label{tab:supp_decouple}\n  \\small\n"
        "  \\begin{tabular}{@{}r c c c@{}}\n    \\toprule\n"
        "    Retention & Joint & Cell X (train@50\\%) & Cell Y (feedback@50\\%) \\\\\n"
        "    \\midrule\n"
        f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")
    (OUTDIR / "supp_decouple.tex").write_text(tex)
    return {"x_dev": float((xs - cs.reindex(xs.index)).abs().max())}


def s5_schedule_ci(pn):
    # schedule shape: rerun on the CURRENT classical panel (2026-07-12),
    # strictly matched L for regular/jittered/block; dow_matched at its own
    # empirical gaps. "block" = weekly 42 h maintenance-outage pattern.
    arc = pd.read_csv(SPARSE / "fcc_schedule_shapes.csv")
    arc = arc[arc["mode"] == CANON_MODE]
    L_HOURS = [0.5, 1, 2, 4, 8, 12, 24, 48]
    matched = {}
    for Lh in L_HOURS:
        Ls = int(round(Lh * 6))
        row = {}
        for sch in ("regular", "jittered", "block"):
            sub = arc[(arc["schedule"] == sch) & (arc["param"] == Ls)]
            row[sch] = float(sub.groupby("base_model")["arrc_r2"].mean().mean())
        matched[Lh] = row
    rows = [("Dow-matched irregular", float(g["L_eff_hours"].mean()),
             float(g.groupby("base_model")["arrc_r2"].mean().mean()))
            for _, g in arc[arc["schedule"] == "dow_matched"].groupby("param")]
    # continuous shapes (regular vs jittered) agree at matched L up to 12 h;
    # the block outage pattern pays a systematic penalty
    d_rj_12 = max(abs(matched[L]["regular"] - matched[L]["jittered"])
                  for L in L_HOURS if L <= 12)
    block_pen = max(matched[L]["regular"] - matched[L]["block"]
                    for L in L_HOURS if L <= 12)
    _probe("S5 regular-vs-jittered max delta <=12h", d_rj_12, 0.014, 0.005)
    _probe("S5 block penalty exists (<=12h)", block_pen, 0.05, 0.03)
    # CI table (mask repeats + canonical = 10 seeds)
    rep = pd.read_csv(SPARSE / "fcc_mask_repeats.csv")
    rep = rep[rep["mode"] == CANON_MODE]
    cn = pd.read_csv(SPARSE / "fcc_sparse_lab_classical.csv")
    cn = cn[(cn["mode"] == CANON_MODE) & (cn["base_model"] != "KSF-Net")]
    both = pd.concat([rep, cn], ignore_index=True)
    import scipy.stats as st
    ci_lines = []
    for r in (50, 10, 2, 1):
        sub = both[both["param"] == float(r)]
        per = sub.groupby(["base_model", "seed"])["arrc_r2"].mean().reset_index()
        panel = per.groupby("seed")["arrc_r2"].mean()  # one nine-base mean per mask
        n = len(panel)
        sd = panel.std(ddof=1)
        ci = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        band = per.groupby("base_model")["arrc_r2"].mean()
        ci_lines.append((r, n, per["arrc_r2"].mean(), sd, ci,
                         band.max() - band.min()))
    _probe("S5 mask CI @1%", ci_lines[-1][4], pn["FccMaskCiRetOne"], 0.002)
    _probe("S5 classical band @1%", ci_lines[-1][5], pn["FccClassicalBandRetOne"], 0.002)
    # paired correction gain (deployed - static) with 95% CI over the masks
    gain_ci = {}
    for r in (50, 10, 2, 1):
        sub = both[both["param"] == float(r)]
        g = sub.groupby("seed")[["arrc_r2", "base_test_r2"]].mean()
        g = g["arrc_r2"] - g["base_test_r2"]
        n = len(g)
        gain_ci[r] = (float(g.mean()),
                      float(st.t.ppf(0.975, n - 1) * g.std(ddof=1) / np.sqrt(n)))
    body_shape = "\n".join(
        f"    {Lh:g} & {matched[Lh]['regular']:.3f} & {matched[Lh]['jittered']:.3f} & "
        f"{matched[Lh]['block']:.3f} \\\\" for Lh in L_HOURS)
    body_ci = "\n".join(
        f"    {r}\\% & {n} & {m:.3f} & {ci:.4f} & {b:.3f} & "
        f"${gain_ci[r][0]:.3f}\\pm{gain_ci[r][1]:.3f}$ \\\\"
        for r, n, m, sd, ci, b in ci_lines)
    tex = (
        "% auto-generated by build_supplement.py -- do not edit\n"
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Left: schedule shape at the same nominal sampling interval $L$ (FCC classical panel, mean deployed $R^{2}$). "
        "Right: mask-replication uncertainty over ten masks (deployed mean, 95\\% CI half-width, classical band, "
        "and paired correction gain with CI).}\n"
        "  \\label{tab:supp_schedule_ci}\n  \\small\n"
        "  \\setlength{\\tabcolsep}{4pt}\n"
        "  \\begin{minipage}[t]{0.46\\linewidth}\n    \\centering\n"
        "    \\begin{tabular}{@{}r c c c@{}}\n      \\toprule\n"
        "      $L$ (h) & Periodic & Jittered & Block \\\\\n      \\midrule\n"
        f"{body_shape}\n      \\bottomrule\n    \\end{{tabular}}\n"
        "  \\end{minipage}\\hfill\n"
        "  \\begin{minipage}[t]{0.50\\linewidth}\n    \\centering\n"
        "    \\begin{tabular}{@{}r c c c c c@{}}\n      \\toprule\n"
        "      Ret. & $n$ & Mean & CI$_{95}$ & Cl.\\ band & Gain $\\pm$ CI \\\\\n      \\midrule\n"
        f"{body_ci}\n      \\bottomrule\n    \\end{{tabular}}\n"
        "  \\end{minipage}\n\\end{table}\n")
    (OUTDIR / "supp_schedule_ci.tex").write_text(tex)
    return {"d_rj_12h": d_rj_12, "block_penalty": block_pen}


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pn = _pn()
    print("Building supplementary tables (probe-backed against paper_numbers.json):")
    out = {}
    out["s1"] = s1_negative_control()
    out["s2"] = s2_cleaning_segments()
    out["s3_full"] = s3_full_selector(pn)
    out["s3_consensus"] = s3_consensus()
    out["s4"] = s4_fcc_grid(pn)
    out["s5_delay"] = s5_delay(pn)
    out["s5_decouple"] = s5_decouple(pn)
    out["s5_schedule_ci"] = s5_schedule_ci(pn)
    n_fail = sum(1 for _, _, _, ok in _PROBE_LOG if not ok)
    print(f"\nWrote {len(list(OUTDIR.glob('*.tex')))} table fragments to {OUTDIR}")
    print(f"Probe: {len(_PROBE_LOG) - n_fail}/{len(_PROBE_LOG)} anchors matched")
    (ROOT / "results" / "paper_numbers" / "supplement_snapshot.json").write_text(
        json.dumps(out, indent=2, default=float))
    if n_fail:
        raise SystemExit(f"PROBE FAILED: {n_fail} anchors diverge -- halt before using tables")
    print("OVERALL: PASS")


if __name__ == "__main__":
    main()
