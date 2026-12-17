"""Per-base means of the constant-gain extension on Dow: every base, the training-calibrated EMA against
constant-gain OBL (K = 0.83 and 0.74), the decreasing gain, naive correction and persistence.

usage (from the package root):
  python analysis/correctors/reduce_dow_rules.py [--cells CSV ...] [--out DIR]

--cells: the Dow rows written by ext_classical.py and ext_deep.py (one row per base, seed and rule; 628 scored
assays); default analysis/correctors/inputs/dow_rules_by_cell.csv, the same rows without the residual scales
and RMSEs, which are in the units of the data. Writes
DIR/dow_18models_rules_persistence.csv: one row per base, means over the three seeds, sorted by the deployed
R^2 of the training-calibrated EMA. Columns: static base R^2, training-calibrated EMA R^2 ("adaptive"), its
alpha-hat in each seed, constant-gain R^2, decreasing-gain R^2 ("decay1/(n+1)"), naive R^2, and the reduction
in mean squared error relative to persistence (%) of the EMA and the two constant gains.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def reduce(cells):
    c = pd.concat([pd.read_csv(f) for f in cells], ignore_index=True)
    out = []
    for base, g in c.groupby("base_model", sort=False):
        g = g.sort_values("seed")
        m = lambda mode, col="arrc_r2": float(g.loc[g["mode"] == mode, col].mean())
        ea = g[g["mode"] == "ema_adaptive"]
        assert len(ea) == 3 and (ea.n_eval == 628).all(), base
        rec = {"base_model": base, "static": float(ea.base_test_r2.mean()), "adaptive": m("ema_adaptive"),
               "alpha_hat(seeds)": "/".join(f"{x:.2f}" for x in ea.ema_alpha),
               "K0.83": m("obl_constK_0.83"), "K0.74": m("obl_constK_0.74"), "decay1/(n+1)": m("qin_obl"),
               "naive": m("naive"), "skill_adapt%": 100 * m("ema_adaptive", "skill_vs_pers"),
               "skill_K0.83%": 100 * m("obl_constK_0.83", "skill_vs_pers"),
               "skill_K0.74%": 100 * m("obl_constK_0.74", "skill_vs_pers")}
        rec["K0.83-adapt"] = rec["K0.83"] - rec["adaptive"]
        rec["K0.74-adapt"] = rec["K0.74"] - rec["adaptive"]
        out.append(rec)
    return pd.DataFrame(out).sort_values("adaptive", ascending=False, kind="stable")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", nargs="+", default=[os.path.join("analysis", "correctors", "inputs", "dow_rules_by_cell.csv")])
    ap.add_argument("--out", default=os.path.join("analysis", "correctors", "out"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    df = reduce(a.cells)
    df.to_csv(os.path.join(a.out, "dow_18models_rules_persistence.csv"), index=False)
    print(f"dow_18models_rules_persistence.csv: {len(df)} bases")


if __name__ == "__main__":
    main()
