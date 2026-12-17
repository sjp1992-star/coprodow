#!/usr/bin/env python3
"""Summary of the Dow re-tuning check of the eight networks, for build_revision_numbers.py.

Reads the network rows of results/per_seed/dow_retune_per_seed.csv: for every network,
the configuration used in the paper ("used", selected on the FCC benchmark) and the best
of 25 Dow trials ("re-tuned"), with R2 per seed on the 628 validation assays, of the
network alone (static_r2) and with the training-calibrated EMA (corrected_r2), and the
search objective of the re-tuned configuration (inner_cv_r2). Writes a JSON with the
per-seed values, their means, the static seed standard deviation, and the ranges and
counts quoted in Section 3.3. The JSON holds R2 values only.

Run from the package root:
  python analysis/revision_numbers/dow_retune_summary.py \
      [--per-seed results/per_seed/dow_retune_per_seed.csv] \
      [--out analysis/revision_numbers/out/dow_retune_summary.json]
"""
import argparse
import json
import os

import pandas as pd

DEEP = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer", "LSTM", "BiLSTM", "GRU"]
LABELS = (("shared", "used"), ("re-tuned", "re-tuned"))   # name in the JSON, configuration in the CSV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-seed", default="results/per_seed/dow_retune_per_seed.csv")
    ap.add_argument("--out", default="analysis/revision_numbers/out/dow_retune_summary.json")
    a = ap.parse_args()

    d = pd.read_csv(a.per_seed)
    d = d[d["family"] == "network"]
    if sorted(d["model"].unique()) != sorted(DEEP):
        raise SystemExit(f"networks in {a.per_seed}: {sorted(d['model'].unique())}")
    seeds = sorted(int(s) for s in d["seed"].unique())
    pers = sorted(set(d["persistence_r2"].round(5)))
    if len(pers) != 1:
        raise SystemExit(f"persistence differs between rows: {pers}")
    pers = pers[0]

    summ = {}
    for m in DEEP:
        for lab, conf in LABELS:
            x = d[(d["model"] == m) & (d["configuration"] == conf)].set_index("seed")
            if x.index.duplicated().any():
                raise SystemExit(f"{m} {conf}: a seed occurs twice")
            st = [x.loc[k, "static_r2"] if k in x.index else float("nan") for k in seeds]
            co = [x.loc[k, "corrected_r2"] if k in x.index else float("nan") for k in seeds]
            cvr = None
            if lab == "re-tuned":
                cv = x["inner_cv_r2"].unique()
                if len(cv) != 1:
                    raise SystemExit(f"{m}: inner_cv_r2 differs between seeds: {cv}")
                cvr = float(cv[0])
            summ.setdefault(m, {})[lab] = dict(static=st, corrected=co,
                                               static_mean=float(pd.Series(st).mean()),
                                               corrected_mean=float(pd.Series(co).mean()),
                                               static_sd=float(pd.Series(st).std(ddof=1)),
                                               inner_cv_r2=cvr)

    d_static = {m: summ[m]["re-tuned"]["static_mean"] - summ[m]["shared"]["static_mean"] for m in DEEP}
    d_corr = {m: summ[m]["re-tuned"]["corrected_mean"] - summ[m]["shared"]["corrected_mean"] for m in DEEP}
    above = {lab: [m for m in DEEP if summ[m][lab]["corrected_mean"] > pers] for lab, _ in LABELS}
    gain = {lab: all(summ[m][lab]["corrected_mean"] > summ[m][lab]["static_mean"] for m in DEEP)
            for lab, _ in LABELS}
    cv_vals = [summ[m]["re-tuned"]["inner_cv_r2"] for m in DEEP]
    summary = dict(
        source=dict(per_seed=a.per_seed, mode="ema_adaptive"),
        persistence_r2=pers, seeds=seeds,
        inner_cv_r2_range=[min(cv_vals), max(cv_vals)],
        delta_static_mean=d_static, delta_static_range=[min(d_static.values()), max(d_static.values())],
        delta_corrected_mean=d_corr, delta_corrected_range=[min(d_corr.values()), max(d_corr.values())],
        corrected_above_persistence=above,
        corrected_margin_over_persistence={lab: {m: summ[m][lab]["corrected_mean"] - pers for m in DEEP}
                                           for lab, _ in LABELS},
        correction_beats_static_for_all=gain,
        per_network=summ,
    )
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(summary, indent=1) + "\n")
    print(f"{a.out}: persistence {pers}, networks above persistence: shared {len(above['shared'])}, "
          f"re-tuned {len(above['re-tuned'])}")


if __name__ == "__main__":
    main()
