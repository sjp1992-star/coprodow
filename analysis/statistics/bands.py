#!/usr/bin/env python3
"""Bands of deployed R^2 with and without the bases whose static fit is degenerate (static R^2 below zero).

Source: the result CSVs of the pipeline (results/sparse_lab), mode ema_adaptive, seed means; FCC on the three
canonical masks, averaged over the eight densities as in Table 1 and per density.  Bands are given two ways: from
the unrounded per-base means ("..._band") and, as the paper's macros do (build_paper_numbers.py, BandWidth<ds>), as
max minus min of the per-base means rounded to 3 d.p. ("..._band_3dp"), so that a band matches the quoted min and max.
The tables use the 3-d.p. version.

usage: bands.py --canon results/sparse_lab --out DIR [--fcc-deep CSV]"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap_lib as T
ap = argparse.ArgumentParser(); ap.add_argument("--canon", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--fcc-deep", default=None, help="FCC deep CSV to use instead of <canon>/fcc_sparse_lab_deep.csv")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
def load(f):
    d = pd.read_csv(f if os.path.isabs(f) else os.path.join(a.canon, f)); return d[d["mode"] == "ema_adaptive"]
fcc_deep = a.fcc_deep or os.path.join(a.canon, "fcc_sparse_lab_deep.csv")
fcc = pd.concat([load("fcc_sparse_lab_classical.csv"), load(os.path.abspath(fcc_deep))])
dow = pd.concat([load("dow_real_cadence_classical.csv"), load("dow_real_cadence_deep.csv")])
fcc = fcc[fcc.seed.isin([42, 52, 62])]
rows = []
# per-base table (seed means; FCC averaged over 8 densities, as in Table 1)
for proc, d in [("Dow", dow), ("FCC", fcc)]:
    g = d.groupby("base_model").agg(static=("base_test_r2", "mean"), deployed=("arrc_r2", "mean"),
                                    pers=("persistence_r2", "mean")).reset_index()
    g["family"] = g.base_model.map(T.FAMILY); g["process"] = proc
    g["degenerate"] = g.static < 0
    rows.append(g)
per = pd.concat(rows)
per.to_csv(os.path.join(a.out, "per_base_static_deployed.csv"), index=False)
def band(s): return float(s.max() - s.min())
def band3(s): return float(round(s.round(3).max() - s.round(3).min(), 3))
out = []
for proc in ["Dow", "FCC"]:
    g = per[per.process == proc]
    for setname, sel in [("all valid", ~g.degenerate), ("all incl. degenerate", g.index == g.index),
                         ("classical+hybrid valid", g.family.isin(["classical", "hybrid"]) & ~g.degenerate),
                         ("classical+hybrid incl. degenerate", g.family.isin(["classical", "hybrid"])),
                         ("classical (9)", g.family == "classical")]:
        s = g[sel]
        out.append({"process": proc, "set": setname, "n": len(s),
                    "static_min": s.static.min(), "static_max": s.static.max(), "static_spread": band(s.static),
                    "static_sd": s.static.std(ddof=1),
                    "deployed_min": s.deployed.min(), "deployed_max": s.deployed.max(),
                    "deployed_band": band(s.deployed), "deployed_band_3dp": band3(s.deployed),
                    "deployed_sd": s.deployed.std(ddof=1),
                    "degenerate_in_set": " ".join(s[s.degenerate].base_model)})
bands = pd.DataFrame(out)
bands.to_csv(os.path.join(a.out, "bands_with_without_degenerate.csv"), index=False)
# FCC per density: band with/without KSF-Net, all valid vs classical+hybrid
pl = fcc.groupby(["param", "base_model"]).agg(static=("base_test_r2", "mean"), deployed=("arrc_r2", "mean")).reset_index()
pl["family"] = pl.base_model.map(T.FAMILY)
degen = set(per[(per.process == "FCC") & per.degenerate].base_model)
r = []
for p, s in pl.groupby("param"):
    v = s[~s.base_model.isin(degen)]
    ch = s[s.family.isin(["classical", "hybrid"])]
    chv = ch[~ch.base_model.isin(degen)]
    k = s[s.base_model.isin(degen)]
    r.append({"ret": p, "band_all_valid": band(v.deployed), "band_all_incl_degenerate": band(s.deployed),
              "band_classical_hybrid_valid": band(chv.deployed), "band_classical_hybrid_incl": band(ch.deployed),
              "band_classical9": band(s[s.family == "classical"].deployed),
              "band_all_valid_3dp": band3(v.deployed), "band_all_incl_degenerate_3dp": band3(s.deployed),
              "band_classical_hybrid_valid_3dp": band3(chv.deployed), "band_classical_hybrid_incl_3dp": band3(ch.deployed),
              "band_classical9_3dp": band3(s[s.family == "classical"].deployed),
              "degenerate_deployed": " ".join(f"{b}={x:.3f}" for b, x in zip(k.base_model, k.deployed)),
              "degenerate_static": " ".join(f"{b}={x:.3f}" for b, x in zip(k.base_model, k.static)),
              "valid_min": v.deployed.min(), "valid_max": v.deployed.max(),
              "chv_min": chv.deployed.min(), "chv_max": chv.deployed.max()})
pd.DataFrame(r).sort_values("ret", ascending=False).to_csv(os.path.join(a.out, "fcc_bands_per_density.csv"), index=False)
def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()
srcs = [os.path.join(a.canon, f) for f in ["fcc_sparse_lab_classical.csv", "dow_real_cadence_classical.csv",
                                           "dow_real_cadence_deep.csv"]] + [os.path.abspath(fcc_deep)]
json.dump({"sources": {f: sha(f) for f in srcs}, "fcc_seeds": [42, 52, 62], "mode": "ema_adaptive",
           "degenerate_rule": "static seed mean (FCC: over the 8 densities) < 0"},
          open(os.path.join(a.out, "meta_bands.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(bands.round(3).to_string(index=False))
print(pd.DataFrame(r).sort_values("ret", ascending=False).round(3).to_string(index=False))
print(per[per.degenerate].round(3).to_string(index=False))
