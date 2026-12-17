#!/usr/bin/env python3
"""Revision macros (RevNum...) and two FCC supplementary tables.

Computes, from the result files of the benchmark pipeline, the numbers that the
revised manuscript prints through the RevNum... macros, and writes the supplementary
tables "FCC persistence and correction rules versus label retention"
(tab:supp_fcc_persistence) and "Reduction in mean squared error of each corrected
classical base relative to persistence" (tab:supp_fcc_skill_base).

Run from the package root; the defaults are shown.
  --fcc-classical FILE   figures/inputs/fcc_sparse_lab_classical_fullprec.csv
                         (FCC results, masks 42/52/62)
  --fcc-repeats FILE     figures/inputs/fcc_mask_repeats_fullprec.csv
                         (FCC results, masks 72-132)
                         These are results/sparse_lab/fcc_sparse_lab_classical.csv and
                         fcc_mask_repeats.csv with the persistence R2 and the mean
                         squared errors at full precision (figures/src/
                         prep_fullprec_inputs.py). The 5-decimal files give the same
                         macros; a few cells of the two tables then differ in the last
                         printed digit.
  --paper-numbers FILE   results/paper_numbers/paper_numbers.tex (rule-table
                         differences are taken from the displayed macros)
  --dow-rules FILE       analysis/correctors/inputs/dow_18models_rules_persistence.csv:
                         Dow R2 of every base with the training-calibrated EMA and
                         the two constant gains (3-seed means, 628 scored assays)
  --fcc-ext FILE ...     analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv:
                         per-cell FCC results of a re-fit of the classical bases on
                         the ten masks that adds the modes obl_constK_0.83 and
                         obl_constK_0.74 (an empty list leaves them TBD)
  --constk-fallback FILE JSON with constant-gain summaries, used only when --fcc-ext
                         does not cover the base set (not used for the paper)
  --bases nine|five      classical base set of the persistence comparison (nine)
  --dow-retune FILE      analysis/revision_numbers/out/dow_retune_summary.json, written
                         by dow_retune_summary.py (Dow re-tuning check, Sec. 3.3)
  --out DIR              analysis/revision_numbers/out; writes revision_numbers.tex,
                         supp_fcc_persistence.tex, supp_fcc_skill_base.tex,
                         revision_numbers.json

Masks: "canon" = the three canonical masks shared by all eighteen bases
(Tables 1 and 5, Figure 5a); "ten" = all ten masks (density analysis).
Persistence is model-free but is always scored on the same masked-out test
steps as the models; the script checks that it is identical across bases.

One run per table column: the EMA, persistence, MSE-reduction, decreasing-gain and
alpha values come from the result files (--fcc-classical, --fcc-repeats); the constant-gain values
come from the re-fit (--fcc-ext). The re-fit is used only if every base of the set
reproduces the EMA cells of the result files to within the agreement measured
between two machines with the same pinned environment (PLATFORM_TOL: the linear
bases, HistGBDT and XGBoost reproduce bit-for-bit, so 1e-4 allows for the 5-dp
storage of the result files). A re-fit that fails this check, for example one with
an XGBoost build whose row subsampling draws differ, leaves the constant-gain
macros TBD.

The two ten-mask bounds FccConstKMaxDiffMeanTen and FccConstKMaxDiffBaseTen are
rounded to three decimals here; round_up_bounds.py then prints them as upper bounds.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

LEVELS = [50, 30, 20, 10, 5, 3, 2, 1]
LEVEL_WORD = {50: "FiveZero", 30: "ThreeZero", 20: "TwoZero", 10: "OneZero",
              5: "Five", 3: "Three", 2: "Two", 1: "One"}
SPARSE = [5, 3, 2, 1]            # "5% retention and below"
CANON = [42, 52, 62]
MIN_LABELS = 200                 # same starvation filter as build_paper_numbers.py

BASE_SETS = {
    "nine": ["HistGBDT", "ExtraTrees", "XGBoost", "RandomForest", "PLS",
             "Huber", "Lasso", "ElasticNet", "Ridge"],
    "five": ["HistGBDT", "PLS", "Lasso", "ElasticNet", "Ridge"],
}
SET_WORD = {"nine": "nine", "five": "five"}
LINEAR = ["Ridge", "Lasso", "ElasticNet", "PLS", "Huber"]
ENSEMBLES_WORSE = ["HistGBDT", "RandomForest", "XGBoost"]   # named in the text
DISPLAY = {"RandomForest": "Random forest"}
DOW_CLASSICAL_HYBRID = BASE_SETS["nine"] + ["KSF-Net"]

TBD = r"\textbf{\textcolor{red}{TBD}}"

# Largest |re-fit - canonical| accepted per base, in R2 (static and deployed):
# measured between two machines with the same pinned environment.
PLATFORM_TOL = {"Ridge": 1e-4, "Lasso": 1e-4, "ElasticNet": 1e-4, "PLS": 1e-4,
                "HistGBDT": 1e-4, "XGBoost": 1e-4,
                "RandomForest": 2e-3, "ExtraTrees": 2e-3, "Huber": 0.02}
SET_MEAN_TOL = 5e-4      # base-set EMA mean (8 levels, canonical masks): re-fit vs canonical
NUM_WORD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine"}


def r3(x):
    return TBD if x is None else f"{x:.3f}"


def r2(x):
    return TBD if x is None else f"{x:.2f}"


def pct_text(x):
    """Percent for running text: integer, one decimal below 1.95 in magnitude."""
    if x is None:
        return TBD
    return f"{x:.1f}" if abs(x) < 1.95 else f"{x:.0f}"


def pct_table(x):
    if x is None:
        return TBD
    s = f"{x:.1f}"
    return s.replace("-", "$-$") if x < 0 else s


def load_fcc(classical, repeats):
    cols = ["base_model", "seed", "param", "mode", "n_train_labels", "base_test_r2",
            "persistence_r2", "arrc_r2", "ema_alpha", "arrc_rmse", "persistence_rmse"]
    a = pd.read_csv(classical, usecols=cols)
    b = pd.read_csv(repeats, usecols=cols)
    d = pd.concat([a, b], ignore_index=True)
    d = d[d["n_train_labels"] >= MIN_LABELS]
    d["param"] = d["param"].astype(float)
    return d


def check_cover(df, bases, seeds, what):
    have = set(map(tuple, df[["base_model", "seed", "param"]].drop_duplicates().values))
    need = {(b, s, float(l)) for b in bases for s in seeds for l in LEVELS}
    miss = need - have
    if miss:
        raise SystemExit(f"{what}: {len(miss)} of {len(need)} cells missing, e.g. {sorted(miss)[:3]}")


def persistence(d, seeds):
    p = d[(d["mode"] == "ema_adaptive") & d["seed"].isin(seeds)]
    spread = p.groupby(["seed", "param"])["persistence_r2"].agg(lambda s: s.max() - s.min()).max()
    if spread > 1e-9:
        raise SystemExit(f"persistence differs across bases within a cell (max spread {spread})")
    one = p.groupby(["seed", "param"])["persistence_r2"].first().reset_index()
    mean = one.groupby("param")["persistence_r2"].mean()
    sd = one.groupby("param")["persistence_r2"].std(ddof=1)
    return {l: float(mean[float(l)]) for l in LEVELS}, {l: float(sd[float(l)]) for l in LEVELS}


def cell_means(d, mode, bases, seeds, col="arrc_r2"):
    x = d[(d["mode"] == mode) & d["base_model"].isin(bases) & d["seed"].isin(seeds)]
    check_cover(x, bases, seeds, f"{mode} {col}")
    return {l: float(x[x["param"] == float(l)][col].mean()) for l in LEVELS}


def skill(d, bases, seeds):
    x = d[(d["mode"] == "ema_adaptive") & d["base_model"].isin(bases) & d["seed"].isin(seeds)].copy()
    check_cover(x, bases, seeds, "skill")
    # MSE ratio from the RMSE columns: R2 is stored to 5 dp, and 1 - R2 is ~0.005 at dense feedback
    x["skill"] = 100.0 * (1.0 - (x["arrc_rmse"] / x["persistence_rmse"]) ** 2)
    per_set = {l: float(x[x["param"] == float(l)]["skill"].mean()) for l in LEVELS}
    per_base = {b: {l: float(x[(x["base_model"] == b) & (x["param"] == float(l))]["skill"].mean())
                    for l in LEVELS} for b in bases}
    return per_set, per_base


def platform_check(e, canon, bases):
    """Compare the re-fit's EMA cells with the canonical ones, per base."""
    k = ["base_model", "seed", "param"]
    cols = ["arrc_r2", "base_test_r2", "ema_alpha"]
    m = canon[canon["mode"] == "ema_adaptive"][k + cols].merge(
        e[e["mode"] == "ema_adaptive"][k + cols], on=k, suffixes=("_can", "_ext"))
    report, bad = {}, []
    for b in bases:
        mb = m[m["base_model"] == b]
        if mb.empty:
            bad.append(f"{b}: no cell in common with the canonical results")
            continue
        dmax = float(max((mb["arrc_r2_ext"] - mb["arrc_r2_can"]).abs().max(),
                         (mb["base_test_r2_ext"] - mb["base_test_r2_can"]).abs().max()))
        flips = int((mb["ema_alpha_ext"] != mb["ema_alpha_can"]).sum())
        tol = PLATFORM_TOL.get(b, 1e-4)
        report[b] = {"cells": int(len(mb)), "max_abs_diff": dmax, "alpha_flips": flips, "tol": tol}
        if dmax > tol:
            bad.append(f"{b}: max |re-fit - canonical| = {dmax:.2g} > {tol:g} ({flips} alpha flips)")
    ema_can = float(np.mean(list(cell_means(canon, "ema_adaptive", bases, CANON).values())))
    ema_ext = float(np.mean(list(cell_means(e, "ema_adaptive", bases, CANON).values())))
    report["set_mean_ema_canon_masks"] = {"canonical": ema_can, "refit": ema_ext}
    if abs(ema_ext - ema_can) > SET_MEAN_TOL:
        bad.append(f"base-set EMA mean {ema_ext:.5f} (re-fit) vs {ema_can:.5f} (canonical)")
    return report, bad


def constk_from_ext(paths, bases, canon):
    """Constant-K summaries from the per-cell CSVs of the re-fit, or None."""
    if not paths:
        return None, "no --fcc-ext file given", {}
    frames = [pd.read_csv(p) for p in paths]
    e = pd.concat(frames, ignore_index=True)
    e["param"] = e["param"].astype(float)
    if "n_train_labels" in e.columns:
        e = e[e["n_train_labels"] >= MIN_LABELS]
    e = e.drop_duplicates(subset=["base_model", "seed", "param", "mode"], keep="last")
    seeds10 = sorted(e["seed"].unique())
    if len(seeds10) < 10:
        return None, f"ext files hold {len(seeds10)} masks", {}
    seeds10 = seeds10[:10]
    out = {"canon": {}, "ten": {}, "per_base_ten": {}}
    try:
        for mode in ("ema_adaptive", "obl_constK_0.83", "obl_constK_0.74"):
            x = e[e["mode"] == mode]
            check_cover(x, bases, seeds10, f"ext {mode}")
    except SystemExit as err:
        return None, str(err), {}
    report, bad = platform_check(e, canon, bases)
    if bad:
        return None, "re-fit does not match the canonical run (one platform per table): " + "; ".join(bad), report
    for k in ("0.83", "0.74"):
        m = f"obl_constK_{k}"
        out["canon"][k] = float(np.mean(list(cell_means(e, m, bases, CANON).values())))
        out["ten"][k] = cell_means(e, m, bases, seeds10)
    ema_ext = cell_means(e, "ema_adaptive", bases, seeds10)
    out["maxdiff_mean_ten"] = max(abs(out["ten"][k][l] - ema_ext[l]) for k in ("0.83", "0.74") for l in LEVELS)
    md = 0.0
    for b in bases:
        for k in ("0.83", "0.74"):
            kb = cell_means(e, f"obl_constK_{k}", [b], seeds10)
            eb = cell_means(e, "ema_adaptive", [b], seeds10)
            md = max(md, max(abs(kb[l] - eb[l]) for l in LEVELS))
    out["maxdiff_base_ten"] = md
    out["source"] = "per-cell CSV: " + ", ".join(paths)
    return out, "ok (re-fit matches the canonical EMA cells; see platform_check)", report


def retune_macros(path):
    """Dow re-tuning check of the networks: numbers for the Sec. 3.3 sentence, or TBDs."""
    names = ["DowRetuneInnerCvMin", "DowRetuneInnerCvMax", "DowRetuneStaticDeltaMin",
             "DowRetuneStaticDeltaMax", "DowRetuneCorrDeltaMin", "DowRetuneCorrDeltaMax",
             "DowRetuneAboveShared", "DowRetuneAboveRetuned", "DowRetuneNUnstable",
             "DowRetuneSeedSdMax", "DowRetunePersistence"]
    if not path:
        return {n: TBD for n in names}, ["no --dow-retune file given"]
    rt = json.load(open(path))
    pn = rt["per_network"]
    sgn = lambda x: f"{x:+.2f}"
    unstable = [n for n, v in pn.items() if v["re-tuned"]["static_sd"] > 1.0]
    mac = {
        "DowRetuneInnerCvMin": f"{rt['inner_cv_r2_range'][0]:.2f}",
        "DowRetuneInnerCvMax": f"{rt['inner_cv_r2_range'][1]:.2f}",
        "DowRetuneStaticDeltaMin": sgn(rt["delta_static_range"][0]),
        "DowRetuneStaticDeltaMax": sgn(rt["delta_static_range"][1]),
        "DowRetuneCorrDeltaMin": sgn(rt["delta_corrected_range"][0]),
        "DowRetuneCorrDeltaMax": sgn(rt["delta_corrected_range"][1]),
        "DowRetuneAboveShared": NUM_WORD[len(rt["corrected_above_persistence"]["shared"])],
        "DowRetuneAboveRetuned": NUM_WORD[len(rt["corrected_above_persistence"]["re-tuned"])],
        "DowRetuneNUnstable": NUM_WORD[len(unstable)],
        "DowRetuneSeedSdMax": f"{max(v['re-tuned']['static_sd'] for v in pn.values()):.1f}",
        "DowRetunePersistence": f"{rt['persistence_r2']:.3f}",
    }
    # the sentence names networks; warn when the data no longer fit the words
    warn = []
    deg_sh = sorted(n for n, v in pn.items() if v["shared"]["static_mean"] < 0)
    deg_rt = sorted(n for n, v in pn.items() if v["re-tuned"]["static_mean"] < 0)
    if deg_sh != ["iTransformer"] or deg_rt != ["DLinear", "iTransformer"]:
        warn.append(f"WORDING: degenerate static fits are now shared={deg_sh}, re-tuned={deg_rt}; "
                    "rewrite the Sec. 3.3 re-tuning sentence")
    if not rt["correction_beats_static_for_all"]["shared"] or not rt["correction_beats_static_for_all"]["re-tuned"]:
        warn.append("WORDING: correction no longer beats the static fit for every network")
    return mac, warn


def macro_value(tex, name):
    m = re.search(r"\\newcommand\{\\PaperNum%s\}\{([-0-9.]+)\}" % name, tex)
    if not m:
        raise SystemExit(f"macro PaperNum{name} not found")
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcc-classical", default="figures/inputs/fcc_sparse_lab_classical_fullprec.csv")
    ap.add_argument("--fcc-repeats", default="figures/inputs/fcc_mask_repeats_fullprec.csv")
    ap.add_argument("--paper-numbers", default="results/paper_numbers/paper_numbers.tex")
    ap.add_argument("--dow-rules", default="analysis/correctors/inputs/dow_18models_rules_persistence.csv")
    ap.add_argument("--fcc-ext", nargs="*",
                    default=["analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv"])
    ap.add_argument("--constk-fallback")
    ap.add_argument("--bases", choices=sorted(BASE_SETS), default="nine")
    ap.add_argument("--dow-retune", default="analysis/revision_numbers/out/dow_retune_summary.json")
    ap.add_argument("--out", default="analysis/revision_numbers/out")
    a = ap.parse_args()

    bases = BASE_SETS[a.bases]
    d = load_fcc(a.fcc_classical, a.fcc_repeats)
    seeds10 = sorted(d["seed"].unique())
    if len(seeds10) != 10:
        raise SystemExit(f"expected 10 masks, found {seeds10}")

    V = {"bases": a.bases, "base_list": bases, "masks_ten": [int(s) for s in seeds10]}
    pers_c, _ = persistence(d, CANON)
    pers_t, pers_t_sd = persistence(d, seeds10)
    V["pers_canon"], V["pers_ten"], V["pers_ten_sd"] = pers_c, pers_t, pers_t_sd
    V["pers_canon_mean8"] = float(np.mean(list(pers_c.values())))
    V["pers_ten_mean8"] = float(np.mean(list(pers_t.values())))
    V["ema_canon_mean8"] = float(np.mean(list(cell_means(d, "ema_adaptive", bases, CANON).values())))
    V["ema_ten"] = cell_means(d, "ema_adaptive", bases, seeds10)
    V["ema_ten_mean8"] = float(np.mean(list(V["ema_ten"].values())))
    V["qin_ten"] = cell_means(d, "qin_obl", bases, seeds10)
    V["alpha_ten"] = cell_means(d, "ema_adaptive", bases, seeds10, col="ema_alpha")
    V["skill_ten"], V["skill_base_ten"] = skill(d, bases, seeds10)
    _, all9 = skill(d, BASE_SETS["nine"], seeds10)
    V["skill_base_ten_all9"] = all9

    # constant gain: per-cell CSV first, fallback JSON second, else TBD
    ck, why, V["platform_check"] = constk_from_ext(a.fcc_ext, bases, d)
    V["constk_status"] = why
    for b, r in V["platform_check"].items():
        print(f"platform check {b:24s} {r}")
    if ck is None and a.constk_fallback:
        fb = json.load(open(a.constk_fallback)).get(a.bases)
        if fb:
            ck = {"canon": fb["constK_mean8_canon"],
                  "ten": {k: {int(l): v for l, v in fb["constK_ten"][k].items()} for k in ("0.83", "0.74")},
                  "maxdiff_mean_ten": fb["maxdiff_mean_ten"],
                  "maxdiff_base_ten": fb["maxdiff_base_ten"],
                  "source": "typed fallback: " + json.load(open(a.constk_fallback)).get("source", "")}
            V["constk_status"] = "fallback (typed values, 4 dp; incomplete per level)"
    V["constk"] = ck

    # XGBoost: spread over the ten masks (each mask seed also reseeds the model),
    # a yardstick for differences between XGBoost builds
    xg = d[(d["base_model"] == "XGBoost") & (d["mode"] == "ema_adaptive") & d["seed"].isin(seeds10)]
    check_cover(xg, ["XGBoost"], seeds10, "XGBoost static")
    V["xgb_static_sd_ten"] = {l: float(xg[xg["param"] == float(l)]["base_test_r2"].std(ddof=1)) for l in LEVELS}

    # Dow re-tuning check of the networks
    rt_mac, rt_warn = retune_macros(a.dow_retune)
    V["dow_retune_warnings"] = rt_warn
    for w in rt_warn:
        print("WARNING:", w)

    # Dow constant gain versus EMA (628 scored assays, 3-seed means)
    dr = pd.read_csv(a.dow_rules)
    gaps = []
    for _, row in dr.iterrows():
        for k in ("K0.83", "K0.74"):
            gaps.append((row["base_model"], k, float(row[k]) - float(row["adaptive"])))
    ch = [g for g in gaps if g[0] in DOW_CLASSICAL_HYBRID]
    deep = [g for g in gaps if g[0] not in DOW_CLASSICAL_HYBRID]
    if len({g[0] for g in ch}) != len(DOW_CLASSICAL_HYBRID):
        raise SystemExit("Dow rules file lacks some classical or hybrid bases")
    V["dow_constk_classical_maxabs"] = max(abs(g[2]) for g in ch)
    V["dow_constk_deep_maxgain"] = max(g[2] for g in deep)
    V["dow_constk_deep_maxgain_base"] = max(deep, key=lambda g: g[2])[0]

    pn = open(a.paper_numbers).read()
    V["rule_qin_gap_dow"] = round(macro_value(pn, "RuleMeanEmaAdaptiveDow") - macro_value(pn, "RuleMeanQinOblDow"), 6)
    V["rule_qin_gap_fcc"] = round(macro_value(pn, "RuleMeanEmaAdaptiveFcc") - macro_value(pn, "RuleMeanQinOblFcc"), 6)

    sk = V["skill_ten"]
    lin = [V["skill_base_ten"][b][50] for b in bases if b in LINEAR]
    ens = [V["skill_base_ten"][b][50] for b in bases if b in ENSEMBLES_WORSE]
    fcc_base_gap = None if ck is None else ck["maxdiff_base_ten"]
    both_gap = V["dow_constk_classical_maxabs"] if fcc_base_gap is None else max(V["dow_constk_classical_maxabs"], fcc_base_gap)

    M = []   # (name, text, definition)
    def add(name, text, definition):
        M.append((name, text, definition))

    add("FccSetSize", SET_WORD[a.bases], "classical bases in the FCC persistence comparison")
    add("FccPersMeanEightCanon", r3(V["pers_canon_mean8"]), "FCC persistence R2, mean of 8 levels, 3 canonical masks")
    add("FccEmaSetMeanEightCanon", r3(V["ema_canon_mean8"]), "FCC training-calibrated EMA R2, mean over the base set, 8 levels, 3 canonical masks")
    add("FccPersRetFiveZeroTen", r3(pers_t[50]), "FCC persistence R2 at 50%, mean of 10 masks")
    add("FccPersRetOneTen", r3(pers_t[1]), "FCC persistence R2 at 1%, mean of 10 masks")
    add("FccSkillRetFiveZeroTen", pct_text(sk[50]), "MSE reduction vs persistence (%) at 50%, base set x 10 masks (mean of per-cell values)")
    add("FccSkillRetOneZeroTen", pct_text(sk[10]), "same at 10%")
    add("FccSkillLowMinTen", pct_text(min(sk[l] for l in SPARSE)), "same, minimum over 5%, 3%, 2%, 1%")
    add("FccSkillLowMaxTen", pct_text(max(sk[l] for l in SPARSE)), "same, maximum over 5%, 3%, 2%, 1%")
    add("FccSkillMaxTen", pct_text(max(sk.values())), "same, maximum over all levels")
    add("FccSkillLinearMaxRetFiveZeroTen", pct_text(max(lin)), "largest MSE reduction at 50% among the linear bases (10 masks)")
    add("FccSkillEnsMinRetFiveZeroTen", pct_text(min(-x for x in ens)), "smallest MSE increase at 50% among HistGBDT, random forest, XGBoost (10 masks)")
    add("FccSkillEnsMaxRetFiveZeroTen", pct_text(max(-x for x in ens)), "largest MSE increase at 50% among HistGBDT, random forest, XGBoost (10 masks)")
    add("FccQinMinTen", r2(min(V["qin_ten"].values())), "decreasing gain 1/(n+1), lowest level mean, base set x 10 masks")
    add("FccQinMaxTen", r2(max(V["qin_ten"].values())), "decreasing gain 1/(n+1), highest level mean, base set x 10 masks")
    add("FccConstKEightyThreeSetCanon", r3(None if ck is None else ck["canon"]["0.83"]), "constant K=0.83, base set, mean of 8 levels, 3 canonical masks")
    add("FccConstKSeventyFourSetCanon", r3(None if ck is None else ck["canon"]["0.74"]), "constant K=0.74, same")
    add("FccConstKMaxDiffMeanTen", r3(None if ck is None else ck["maxdiff_mean_ten"]), "max over levels and K of |constant K - EMA| of the base-set means, 10 masks")
    add("FccConstKMaxDiffBaseTen", r3(fcc_base_gap), "max over bases, levels and K of |constant K - EMA|, 10-mask means")
    add("DowConstKClassicalMaxGap", r3(V["dow_constk_classical_maxabs"]), "Dow max |constant K - EMA| over the 9 classical bases and KSF-Net, both K")
    add("ConstKClassicalMaxGapBoth", r3(both_gap), "max of the Dow and FCC classical gaps (Dow only while FCC is TBD)")
    add("DowConstKDeepMaxGain", r3(V["dow_constk_deep_maxgain"]), f"Dow max (constant K - EMA) over deep bases ({V['dow_constk_deep_maxgain_base']})")
    add("RuleQinGapDow", f"{V['rule_qin_gap_dow']:.2f}", "PaperNumRuleMeanEmaAdaptiveDow - PaperNumRuleMeanQinOblDow")
    add("RuleQinGapFcc", f"{V['rule_qin_gap_fcc']:.2f}", "PaperNumRuleMeanEmaAdaptiveFcc - PaperNumRuleMeanQinOblFcc")
    add("FccXgbStaticSdRetOneTen", r3(V["xgb_static_sd_ten"][1]), "SD over the 10 masks of XGBoost static R2 at 1% (each mask seed also reseeds the model)")
    rt_def = {"DowRetuneInnerCvMin": "Dow re-tuning: lowest inner-CV R2 of the best trial (8 networks)",
              "DowRetuneInnerCvMax": "same, highest",
              "DowRetuneStaticDeltaMin": "re-tuned minus shared static R2 (3-seed means), lowest over networks",
              "DowRetuneStaticDeltaMax": "same, highest",
              "DowRetuneCorrDeltaMin": "re-tuned minus shared corrected (EMA) R2, lowest over networks",
              "DowRetuneCorrDeltaMax": "same, highest",
              "DowRetuneAboveShared": "networks whose corrected R2 exceeds persistence, shared configurations (word)",
              "DowRetuneAboveRetuned": "same, re-tuned configurations (word)",
              "DowRetuneNUnstable": "re-tuned networks with static seed SD above 1 (word)",
              "DowRetuneSeedSdMax": "largest static seed SD over the re-tuned networks",
              "DowRetunePersistence": "Dow persistence R2 in the re-tuning table"}
    for n, t in rt_mac.items():
        add(n, t, rt_def[n])

    lines = ["% Auto-generated by build_revision_numbers.py -- DO NOT EDIT MANUALLY.",
             f"% Base set: {a.bases} ({', '.join(bases)}); masks: canon = {CANON}, ten = {V['masks_ten']}.",
             f"% Constant-gain source: {V['constk_status']}.",
             r"\providecommand{\RevNumTBD}{" + TBD + "}"]
    for name, text, definition in M:
        lines.append(f"% {definition}")
        lines.append(r"\newcommand{\RevNum%s}{%s}" % (name, text))
    if ck is not None and "fallback" in V["constk_status"]:
        lines.append("% Check: constant-gain values are typed fallbacks; K=0.74 canon mean 0.9375 sits on a rounding boundary.")
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/revision_numbers.tex", "w").write("\n".join(lines) + "\n")

    # table tab:supp_fcc_persistence
    def kcell(k, l):
        if ck is None:
            return TBD
        v = ck["ten"][k].get(l)
        return TBD if v is None else f"{v:.3f}"
    rows = []
    for l in LEVELS:
        w = LEVEL_WORD[l]
        rows.append(
            f"    {l}\\% & \\PaperNumFccSparsityHoursRet{w} & {pers_t[l]:.3f} $\\pm$ {pers_t_sd[l]:.3f} & "
            f"{pers_c[l]:.3f} & {V['ema_ten'][l]:.3f} & {pct_table(sk[l])} & {kcell('0.83', l)} & {kcell('0.74', l)} & "
            f"{V['qin_ten'][l]:.3f} & {V['alpha_ten'][l]:.2f} \\\\")
    kmean = {k: (None if ck is None or len(ck["ten"][k]) < 8 else float(np.mean(list(ck["ten"][k].values()))))
             for k in ("0.83", "0.74")}
    rows.append("    \\midrule")
    rows.append(f"    Mean & & {V['pers_ten_mean8']:.3f} & {V['pers_canon_mean8']:.3f} & {V['ema_ten_mean8']:.3f} & & "
                f"{r3(kmean['0.83'])} & {r3(kmean['0.74'])} & {float(np.mean(list(V['qin_ten'].values()))):.3f} & \\\\")
    word = SET_WORD[a.bases]
    s61 = [r"\begin{table}[htbp]", r"  \centering",
           r"  \caption{FCC persistence and correction rules versus label retention (the " + word +
           r" classical bases, ten masks). Persistence: mean $\pm$ SD over the ten masks, and the mean over the three "
           r"canonical masks used in Tables~1 and~5 of the main text. Training-calibrated EMA, constant-gain OBL "
           r"(constant $K$) and decreasing gain ($K=1/(n{+}1)$): deployed $R^{2}$ averaged over bases and masks. MSE red.: "
           r"reduction in mean squared error of the training-calibrated EMA relative to persistence (\%), averaged over "
           r"bases and masks. $\hat{\alpha}$: mean selected EMA weight. Last row: mean of the eight levels.}",
           r"  \label{tab:supp_fcc_persistence}", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}",
           r"  \begin{tabular}{@{}rr cc cc cc cc@{}}", r"    \toprule",
           r"    & & \multicolumn{2}{c}{Persistence} & & & \multicolumn{2}{c}{OBL} & & \\",
           r"    \cmidrule(lr){3-4}\cmidrule(lr){7-8}",
           r"    Retention & Gap (h) & ten masks & canonical & Calibrated EMA & MSE red. (\%) & $K{=}0.83$ & $K{=}0.74$ & Decreasing & $\hat{\alpha}$ \\",
           r"    \midrule"] + rows + [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    open(f"{a.out}/supp_fcc_persistence.tex", "w").write("% Auto-generated by build_revision_numbers.py -- DO NOT EDIT MANUALLY.\n" + "\n".join(s61) + "\n")

    # table tab:supp_fcc_skill_base: MSE reduction per base
    rows = []
    for b in bases:
        vals = " & ".join(pct_table(V["skill_base_ten"][b][l]) for l in LEVELS)
        rows.append(f"    {DISPLAY.get(b, b)} & {vals} \\\\")
    rows.append("    \\midrule")
    rows.append("    Mean & " + " & ".join(pct_table(sk[l]) for l in LEVELS) + " \\\\")
    s6b = [r"\begin{table}[htbp]", r"  \centering",
           r"  \caption{Reduction in mean squared error of each corrected classical base relative to persistence on FCC "
           r"(\%, training-calibrated EMA, mean over ten masks). Negative values: larger error than persistence.}",
           r"  \label{tab:supp_fcc_skill_base}", r"  \footnotesize",
           r"  \begin{tabular}{@{}l rrrrrrrr@{}}", r"    \toprule",
           "    Base & " + " & ".join(f"{l}\\%" for l in LEVELS) + r" \\", r"    \midrule"] + rows + \
          [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    open(f"{a.out}/supp_fcc_skill_base.tex", "w").write("% Auto-generated by build_revision_numbers.py -- DO NOT EDIT MANUALLY.\n" + "\n".join(s6b) + "\n")

    V["macros"] = {n: t for n, t, _ in M}
    json.dump(V, open(f"{a.out}/revision_numbers.json", "w"), indent=1, default=float)
    for n, t, _ in M:
        print(f"{n:34s} {t}")
    print("constant-gain status:", V["constk_status"])


if __name__ == "__main__":
    main()
