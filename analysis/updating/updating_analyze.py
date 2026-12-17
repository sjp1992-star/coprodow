#!/usr/bin/env python3
"""Summarise the rows of updating_run.py into the comparison tables.

  python analysis/updating/updating_analyze.py --rows MAIN/rows.csv MAIN_FRZ/rows.csv \
      --cache MAIN/cache MAIN_FRZ/cache --out DIR

Every comparison is paired: the same process record, feedback mask, perturbation
and scoring support for the method and for its reference.  Effects are the
relative change of MSE, 100 (MSE_m / MSE_ref - 1): negative = the method is
better.  References:

  ema      canonical static base + training-calibrated EMA (the paper's method,
           the control of every table)
  frz+ema  the same base family with the number of PLS components and the EMA
           weight re-selected by the SAME training forward simulation as the dual
           arms, never updated (HistGBDT: frzgb+ema, weight re-selected).  The
           dual arm against this reference is the effect of model updating alone.
  ema_rob  for the outlier scenario: every arm carries the same Huber gate and is
           compared with the gated EMA.

Across masks we report the mean, min and max and how many masks the method wins.
Dow k = 1 has one feedback mask (every assay returns) and k = 2 two; identical
masks are counted once except in the outlier scenario, whose contamination
differs by seed.  Within one mask, a moving-block bootstrap of the per-step
squared errors gives a 95 % interval (block = 1 day of process time).
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd

SEEDS = [42, 52, 62, 72]
LABEL = {"persistence": "Persistence", "static": "Static base", "ema": "Static + EMA (control)",
         "frz": "Static, k re-selected", "frz+ema": "Static + EMA, k and alpha re-selected",
         "frzgb": "Static HistGBDT", "frzgb+ema": "Static HistGBDT + EMA, alpha re-selected",
         "rpls": "EW-RPLS", "rpls+ema": "EW-RPLS + EMA", "mwpls": "MW-PLS", "mwpls+ema": "MW-PLS + EMA",
         "mwgb": "MW-HistGBDT", "mwgb+ema": "MW-HistGBDT + EMA"}
FRZ_OF = {"rpls+ema": "frz+ema", "mwpls+ema": "frz+ema", "mwgb+ema": "frzgb+ema",
          "rpls": "frz", "mwpls": "frz", "mwgb": "frzgb"}
SETTING = {("fcc", 10.0): "FCC 10 % (1.7 h)", ("fcc", 1.0): "FCC 1 % (17 h)",
           ("dow", 1.0): "Dow, every assay (9.5 h)", ("dow", 4.0): "Dow, every 4th assay (38 h)"}


def mask_key(process, density, seed, scenario):
    if scenario == "outliers":                 # contamination differs by seed
        return f"s{int(seed)}"
    if process == "dow":
        k = int(density)
        return f"k{k}o{(SEEDS.index(int(seed)) % k) if int(seed) in SEEDS else 0}"
    return f"s{int(seed)}"


def load_rows(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["hyper"] = df["hyper"].fillna("").astype(str)
    df = df.drop_duplicates(subset=["cell", "scenario", "size", "method", "hyper"], keep="last")
    df["mask"] = [mask_key(p, d, s, sc) for p, d, s, sc in
                  zip(df["process"], df["density"], df["seed"], df["scenario"])]
    df = df.sort_values("seed").drop_duplicates(
        subset=["process", "base_model", "density", "mask", "scenario", "size", "method", "hyper"], keep="first")
    df["scen_size"] = df["scenario"] + ":" + df["size"].map(lambda v: f"{v:+g}" if v else "0")
    return df


def rel(a, b):
    return 100.0 * (a / b - 1.0)


def paired(df, ref_of, metric="mse", methods=None):
    """Per-mask relative change of `metric` of each method against its reference
    (ref_of: method -> reference method name, or a single name)."""
    d = df[df["selected"]]
    key = ["process", "base_model", "density", "mask", "scenario", "size"]
    vals = d.set_index(key + ["method"])[metric]
    r2 = d.set_index(key + ["method"])["r2"]
    out = []
    for idx, v in vals.items():
        *k, meth = idx
        if methods is not None and meth not in methods:
            continue
        ref = ref_of(meth) if callable(ref_of) else ref_of
        if ref is None or ref == meth:
            continue
        kr = tuple(k) + (ref,)
        if kr not in vals.index:
            continue
        out.append(dict(zip(key, k), method=meth, ref=ref, r2=r2[idx], ref_r2=r2[kr],
                        rel=rel(v, vals[kr]), win=int(v < vals[kr])))
    return pd.DataFrame(out)


def summarise(p):
    if p.empty:
        return p
    g = p.groupby(["process", "base_model", "density", "scenario", "size", "method", "ref"])
    return g.agg(n_masks=("mask", "nunique"), r2=("r2", "mean"), ref_r2=("ref_r2", "mean"),
                 rel_mean=("rel", "mean"), rel_min=("rel", "min"), rel_max=("rel", "max"),
                 wins=("win", "sum")).reset_index()


def block_boot(e_m, e_c, block, B=2000, seed=0):
    """95 % moving-block bootstrap interval of 100 (MSE_m / MSE_c - 1)."""
    n = len(e_m)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    sm = e_m[idx].mean(1)
    sc = e_c[idx].mean(1)
    r = 100 * (sm / sc - 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def bootstrap(cache_dirs, contrasts, block_fcc=144, block_dow=3):
    """contrasts: list of (method, reference).  Prediction files with the same name
    in several cache dirs (main run, matched-control run) are merged."""
    files = defaultdict(list)
    for c in cache_dirs:
        for f in glob.glob(os.path.join(c, "*.npz")):
            files[os.path.basename(f)[:-4]].append(f)
    rows = []
    for name, fs in sorted(files.items()):
        z = {}
        for f in fs:
            with np.load(f) as zz:
                for k in zz.files:
                    z.setdefault(k, zz[k])
        if "ema" not in z:
            continue
        proc = name.split("_")[0]
        ev = z["ev"].astype(bool)
        yt = z["y_true"].astype(float)
        blk = block_fcc if proc == "fcc" else block_dow     # Dow: 3 assays ~ 1 day
        for m, ref in contrasts:
            if m not in z or ref not in z:
                continue
            em = (yt - z[m].astype(float))[ev] ** 2
            ec = (yt - z[ref].astype(float))[ev] ** 2
            lo, hi = block_boot(em, ec, blk)
            rows.append({"file": name, "method": m, "ref": ref, "rel": rel(em.mean(), ec.mean()),
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def oracle(df):
    o = []
    for (proc, base, dens, mask, scen, size), g in df.groupby(
            ["process", "base_model", "density", "mask", "scenario", "size"]):
        ge = g[g["method"] == "ema"]
        if ge.empty:
            continue
        best_ema, sel_ema = ge["mse"].min(), ge[ge["selected"]]["mse"].min()
        for fam in ["frz+ema", "rpls", "rpls+ema", "mwpls", "mwpls+ema", "mwgb", "mwgb+ema"]:
            gf = g[g["method"] == fam]
            if len(gf) < 2:                     # no oracle grid for this family
                continue
            o.append({"process": proc, "base_model": base, "density": dens, "mask": mask,
                      "scenario": scen, "size": size, "method": fam,
                      "oracle_vs_ema_oracle": rel(gf["mse"].min(), best_ema),
                      "oracle_vs_ema": rel(gf["mse"].min(), sel_ema),
                      "selected_vs_ema": rel(gf[gf["selected"]]["mse"].min(), sel_ema),
                      "ema_oracle_vs_ema": rel(best_ema, sel_ema),
                      "oracle_hyper": gf.loc[gf["mse"].idxmin(), "hyper"],
                      "selected_hyper": gf[gf["selected"]]["hyper"].iloc[0] if gf["selected"].any() else ""})
    o = pd.DataFrame(o)
    if o.empty:
        return o, o
    og = o.groupby(["process", "base_model", "density", "scenario", "size", "method"]).agg(
        n=("mask", "nunique"), oracle_vs_ema_oracle=("oracle_vs_ema_oracle", "mean"),
        oracle_vs_ema=("oracle_vs_ema", "mean"), selected_vs_ema=("selected_vs_ema", "mean"),
        ema_oracle_vs_ema=("ema_oracle_vs_ema", "mean")).reset_index()
    return o, og


def excess(df):
    """Damage each perturbation does to each method: 100 (MSE(scen) - MSE(none)) / MSE_ema(none)."""
    d = df[df["selected"] & (df["scenario"] != "outliers")]
    key = ["process", "base_model", "density", "mask"]
    out = []
    for k, g in d.groupby(key):
        none = g[g["scenario"] == "none"].set_index("method")["mse"]
        if "ema" not in none.index:
            continue
        for _, r in g[g["scenario"] != "none"].iterrows():
            if r["method"] in none.index:
                out.append(dict(zip(key, k), scenario=r["scenario"], size=r["size"], method=r["method"],
                                excess=100 * (r["mse"] - none[r["method"]]) / none["ema"]))
    e = pd.DataFrame(out)
    if e.empty:
        return e
    return e.groupby(["process", "base_model", "density", "scenario", "size", "method"]).agg(
        n_masks=("mask", "nunique"), excess=("excess", "mean"), excess_min=("excess", "min"),
        excess_max=("excess", "max")).reset_index()


def fmt_cell(r):
    if not np.isfinite(r["rel_mean"]):
        return ""
    s = f"{r['rel_mean']:+.0f}"
    if r["n_masks"] > 1:
        s += f" [{r['rel_min']:+.0f}, {r['rel_max']:+.0f}]"
    return s


def main_table(t, rob, order_scen, arms):
    """Wide table: rows (setting, base, arm), columns scenarios; text cells."""
    lines = []
    for (proc, dens) in SETTING:
        for base in ["PLS", "HistGBDT"]:
            tt = t[(t["process"] == proc) & (t["density"] == dens) & (t["base_model"] == base)]
            if tt.empty:
                continue
            ctrl = t[(t["process"] == proc) & (t["density"] == dens) & (t["base_model"] == base)]
            r2c = ctrl.groupby("scen_size")["ref_r2"].mean()
            row = {"setting": SETTING[(proc, dens)], "base": base, "arm": "control R2 (static + EMA)"}
            for sc in order_scen:
                if sc == "outliers:+5":
                    rr = rob[(rob["process"] == proc) & (rob["density"] == dens) & (rob["base_model"] == base)
                             & (rob["method"] == "ema_rob")]
                    row[sc] = f"{rr['r2'].mean():.3f}" if not rr.empty else ""
                else:
                    row[sc] = f"{r2c.get(sc, np.nan):.3f}" if sc in r2c.index else ""
            lines.append(row)
            for arm in arms:
                row = {"setting": SETTING[(proc, dens)], "base": base, "arm": LABEL.get(arm, arm)}
                have = False
                for sc in order_scen:
                    if sc == "outliers:+5":
                        rr = rob[(rob["process"] == proc) & (rob["density"] == dens) & (rob["base_model"] == base)
                                 & (rob["method"] == arm + "_rob")]
                        row[sc] = fmt_cell(rr.iloc[0]) if len(rr) else ""
                    else:
                        rr = tt[(tt["method"] == arm) & (tt["scen_size"] == sc)]
                        row[sc] = fmt_cell(rr.iloc[0]) if len(rr) else ""
                    have |= bool(row[sc])
                if have:
                    lines.append(row)
    return pd.DataFrame(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--cache", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_rows(a.rows)
    df.to_csv(os.path.join(a.out, "rows_dedup.csv"), index=False)

    clean = ["persistence", "static", "frz", "frz+ema", "frzgb+ema", "rpls", "rpls+ema", "mwpls",
             "mwpls+ema", "mwgb", "mwgb+ema"]
    # 1. against the control (canonical static + EMA)
    p = paired(df[~df["method"].str.endswith(("_rob", "_rej"))], "ema", methods=clean)
    p.to_csv(os.path.join(a.out, "vs_ema_by_mask.csv"), index=False)
    t = summarise(p)
    t["scen_size"] = t["scenario"] + ":" + t["size"].map(lambda v: f"{v:+g}" if v else "0")
    t.to_csv(os.path.join(a.out, "vs_ema.csv"), index=False)
    # 2. effect of updating alone: dual arm against the matched static control
    clean_sc = df[df["scenario"] != "outliers"]
    pu = paired(clean_sc, lambda m: FRZ_OF.get(m) if m.endswith("+ema") else None,
                methods=["rpls+ema", "mwpls+ema", "mwgb+ema"])
    # outliers: the same comparison with the Huber gate on both arms
    pu_rob = paired(df[df["scenario"] == "outliers"],
                    lambda m: FRZ_OF.get(m[:-4]) + "_rob" if m.endswith("+ema_rob") else None,
                    methods=["rpls+ema_rob", "mwpls+ema_rob", "mwgb+ema_rob"])
    pu = pd.concat([pu, pu_rob], ignore_index=True)
    pu.to_csv(os.path.join(a.out, "updating_effect_by_mask.csv"), index=False)
    tu = summarise(pu)
    tu.to_csv(os.path.join(a.out, "updating_effect.csv"), index=False)
    # 3. outliers: same Huber gate on every arm, against the gated EMA; and the gate itself
    rob = df[df["method"].str.endswith("_rob") | (df["method"] == "ema")]
    pr = paired(rob[rob["scenario"].isin(["outliers", "none"])],
                lambda m: "ema_rob" if (m.endswith("_rob") and m != "ema_rob") else ("ema" if m == "ema_rob" else None))
    tr = summarise(pr)
    tr.to_csv(os.path.join(a.out, "robust.csv"), index=False)
    prej = paired(df[df["method"].str.endswith("_rej") | (df["method"] == "ema")
                     ][lambda x: x["scenario"].isin(["outliers", "none"])],
                  lambda m: "ema_rej" if (m.endswith("_rej") and m != "ema_rej") else ("ema" if m == "ema_rej" else None))
    summarise(prej).to_csv(os.path.join(a.out, "robust_reject.csv"), index=False)
    # 4. oracle bounds, 5. excess error caused by each perturbation
    o, og = oracle(df)
    if not o.empty:
        o.to_csv(os.path.join(a.out, "oracle_by_mask.csv"), index=False)
        og.to_csv(os.path.join(a.out, "oracle.csv"), index=False)
    ex = excess(df[~df["method"].str.endswith(("_rob", "_rej"))])
    if not ex.empty:
        ex.to_csv(os.path.join(a.out, "excess.csv"), index=False)
    # 6. block bootstrap within masks
    if a.cache and not a.no_boot:
        contrasts = [(m, "ema") for m in ["persistence", "frz+ema", "frzgb+ema", "rpls", "rpls+ema", "mwpls",
                                          "mwpls+ema", "mwgb", "mwgb+ema"]]
        contrasts += [("rpls+ema", "frz+ema"), ("mwpls+ema", "frz+ema"), ("mwgb+ema", "frzgb+ema"),
                      ("ema_rob", "ema"), ("rpls+ema_rob", "ema_rob"), ("mwpls+ema_rob", "ema_rob"),
                      ("rpls_rob", "ema_rob"), ("mwpls_rob", "ema_rob"), ("mwgb_rob", "ema_rob"),
                      ("mwgb+ema_rob", "ema_rob"), ("frz+ema_rob", "ema_rob")]
        bs = bootstrap(a.cache, contrasts)
        bs.to_csv(os.path.join(a.out, "block_bootstrap.csv"), index=False)

    # 7. the main wide table
    order = ["none:0", "bias_step:+1", "gain_step:+0.5", "gain_step:-0.5", "gain_drift:+1", "gain_drift:-1",
             "outliers:+5"]
    tro = tr[(tr["scenario"] == "outliers")].copy()
    arms = ["persistence", "frz+ema", "frzgb+ema", "rpls", "mwpls", "mwgb", "rpls+ema", "mwpls+ema", "mwgb+ema"]
    wide = main_table(t, tro, order, arms)
    wide.to_csv(os.path.join(a.out, "main_table.csv"), index=False)
    print(wide.to_string(index=False))
    if not tu.empty:
        print("\nUpdating alone (dual arm vs matched static control), mean [min, max]:")
        tu["cellstr"] = tu.apply(fmt_cell, axis=1)
        print(tu.pivot_table(index=["process", "base_model", "density", "method"],
                             columns=["scenario", "size"], values="cellstr", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
