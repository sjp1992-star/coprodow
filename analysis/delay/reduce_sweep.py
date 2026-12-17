"""Per-base means of the turnaround and missingness runs: the input files of make_delay_tables.py.

The event-based simulation (delay_sim.sweep, delay_sim.missing) writes one row per base model, seed,
timing condition, replicate and correction variant. This script averages every base model over its
seeds and replicates and keeps, at full precision, only the columns the tables use:

  dow_turnaround_by_base.csv  Dow, ten bases (nine classical and KSF-Net)
  fcc_turnaround_by_base.csv  FCC, nine classical bases at eight retention levels
      param           retention level in % (Dow: 1, unused)
      cond            timing condition (delay_sim/conditions.py)
      variant         correction: newest (Algorithm 1, one update with the newest returned sample),
                      arrival (one update per result in order of arrival), sampled (re-filtered in
                      order of sampling), closedloop_k1 (constant-sampling bias update, gain one),
                      gs17_minmax / gs17_q05_95 (variable-sampling bias update with the minimum and
                      maximum or the 5th and 95th percentiles of the training sampling intervals),
                      kalman_ou (time-stamped Kalman filter), decay_newest (age-decayed EMA)
      n_rows          rows averaged (seeds x replicates)
      r2              deployed R^2
      persistence_r2  R^2 of persistence under the same timing
      out_of_order    share of the returned results overtaken by a later sample
      age_mean_h      mean age (h) of the newest usable result at the scored steps
  fcc_missing_by_base.csv  FCC, zero turnaround, clustered and process-dependent masks
      arm             A: feedback mask only (nine bases); B: training and feedback masks, five refitted bases
      mechanism       bernoulli (random mask), clustered_off12h / clustered_off48h (outages),
                      mnar_high_b0.5 / mnar_high_b1.0 (level-dependent sampling)
      variant         arrival (Algorithm 1; at zero turnaround the three update rules coincide),
                      kalman_ou, decay_arrival (age-decayed EMA)
      base_r2         static base R^2;  realised_retention  share of test steps sampled

usage (from the package root):
  python analysis/delay/reduce_sweep.py --dow DOW_CSV [DOW_CSV ...] --fcc FCC_CSV [FCC_CSV ...] \
      --missing-a ARM_A_CSV --missing-b ARM_B_CSV [--out analysis/delay/inputs]
When a variant appears in more than one file of the same process, the rows of the first file are used.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

TIMING_VARIANTS = ["newest", "arrival", "sampled", "closedloop_k1", "gs17_minmax", "gs17_q05_95",
                   "kalman_ou", "decay_newest"]
MISSING_VARIANTS = ["arrival", "kalman_ou", "decay_arrival"]
TIMING_VALUES = ["r2", "persistence_r2", "out_of_order", "age_mean_h"]
MISSING_VALUES = ["r2", "persistence_r2", "base_r2", "realised_retention"]


def load(paths):
    """Concatenate sweep files; a variant already read from an earlier file is skipped."""
    frames, seen = [], set()
    for p in paths:
        df = pd.read_csv(p)
        new = sorted(set(df.variant) - seen)
        frames.append(df[df.variant.isin(new)])
        seen |= set(new)
    return pd.concat(frames, ignore_index=True)


def by_base(df, keys, values, variants):
    df = df[df.variant.isin(variants)]
    g = df.groupby(keys, sort=True)
    out = g[values].mean()
    out.insert(0, "n_rows", g.size())
    out = out.reset_index()
    order = {v: i for i, v in enumerate(variants)}
    out["_v"] = out.variant.map(order)
    rest = [k for k in keys if k != "variant"]
    out = out.sort_values(rest[:-1] + ["_v", rest[-1]]).drop(columns="_v")
    return out.reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dow", nargs="+", required=True, help="Dow sweep CSV(s)")
    ap.add_argument("--fcc", nargs="+", required=True, help="FCC sweep CSV(s)")
    ap.add_argument("--missing-a", required=True, help="missingness runs, arm A")
    ap.add_argument("--missing-b", required=True, help="missingness runs, arm B")
    ap.add_argument("--out", default=os.path.join("analysis", "delay", "inputs"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    keys = ["param", "cond", "variant", "base"]
    for name, paths in (("dow", a.dow), ("fcc", a.fcc)):
        df = load(paths)
        missing = sorted(set(TIMING_VARIANTS) - set(df.variant))
        if missing:
            raise SystemExit(f"{name}: variants missing from the sweep files: {missing}")
        out = by_base(df, keys, TIMING_VALUES, TIMING_VARIANTS)
        out.to_csv(os.path.join(a.out, f"{name}_turnaround_by_base.csv"), index=False)
        print(f"{name}: {len(df)} rows -> {len(out)} per-base means")
    m = pd.concat([pd.read_csv(a.missing_a), pd.read_csv(a.missing_b)], ignore_index=True)
    out = by_base(m, ["arm", "mechanism", "param", "variant", "base"], MISSING_VALUES, MISSING_VARIANTS)
    out.to_csv(os.path.join(a.out, "fcc_missing_by_base.csv"), index=False)
    print(f"missingness: {len(m)} rows -> {len(out)} per-base means")


if __name__ == "__main__":
    main()
