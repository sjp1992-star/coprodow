#!/usr/bin/env python3
"""FCC predictions made across an interruption of the record: panel C of Table S16 (Supplementary Section S6).

FCC times in the paper are nominal, counted in records of 10 min, but the record is not contiguous. A prediction is
made across an interruption longer than k hours when the record between its newest returned value and the
prediction has a gap of more than k hours. For each retention level and the ten feedback masks, this script
recomputes the reduction in mean squared error of the nine corrected classical bases relative to persistence (the
nine-base value of Table S16, panel A: 1 - mean MSE of the bases / MSE of persistence in each mask, averaged over
the masks) on these sets of scored steps:

  original                     all scored steps (Table S16, panel A)
  excl_pre_only                without the steps scored before the first returned label
  continuous                   only the steps with no gap of more than 10 min since the newest returned value
  gap_le_{1,6,24}h_excl_pre    without the steps scored across an interruption longer than 1, 6 or 24 h and
                               without those scored before the first returned label
  gap_le_{1,6,24}h_keep_pre    the same, keeping the steps scored before the first returned label

Steps scored before the first returned label are compared with the last surviving training label, so the whole
validation block lies between them and their reference value. The 95% intervals use the bootstrap of
paired_effects.py: circular blocks of three 144-record bins and the ten masks resampled jointly, 20,000 replicates,
the same random stream per retention level. For "original" the script checks the value and interval against
analysis/statistics/tables/panel_skill_fcc.csv.

Inputs, none of them in this package:
  --fcc     fcc_normalized_data.csv (public; see data/README.md)
  --dated   the 104,000 FCC records with their time stamps: time in the first column, then the 16 columns of
            fcc_normalized_data.csv in the same order. The time stamps are the data provider's original ones; they
            are not in the public data and are not distributed with this package.
  --cache   the cache folder(s) of `analysis/correctors/ext_classical.py fcc --seeds 42 52 62 72 82 92 102 112 122
            132` (fcc_yte.npy and one fcc_<base>_<seed>_<retention>.npz per cell)
Output: <out>/fcc_interruptions.csv (ret, case, mean_n = scored steps per mask, skill_pct, lo, hi; %), which
analysis/statistics/make_statistics_tables.py reads from analysis/statistics/tables/ for panel C of Table S16, and
<out>/fcc_interruptions_summary.csv (quantity, value), the other numbers that the paper takes from the time stamps:
  record_span_days, test_span_days      days from the first to the last record (all 104,000 records; test block)
  interruptions_gt_{1,6,24}h            interruptions of the test block longer than 1, 6 or 24 h (steps between
                                        consecutive records longer than that)
  interruptions_gt_{1,6,24}h_days       their total length (days)
  across_24h_steps_pct_{ret}            scored steps made across an interruption longer than 24 h (after the
                                        first returned label), as a share of all scored steps (%, mean over masks)
  across_24h_persistence_sse_pct_{ret}  their share of the squared error of persistence (%, mean over the masks)
Prints only these aggregates.

usage: interruptions.py --fcc FCC_CSV --dated DATED_CSV --cache DIR [DIR ...] --out OUTDIR
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STATS = HERE.parent / "statistics"
sys.path.insert(0, str(STATS))
from bootstrap_lib import cbb_counts, fcc_bins, replicate_weights  # noqa: E402

FCC_SHA256 = "0286a76884dbde3c75e77c562fbbe46d372abaa996c0809a5a1fd0d25785fcb1"
TRAIN = slice(9, 83201)       # the training block of the 10-step windows (rows of fcc_normalized_data.csv)
TEST0 = 93600                 # first row of the test block
LEVELS = (50, 30, 20, 10, 5, 3, 2, 1)
SEEDS = range(42, 133, 10)    # the ten feedback masks
THRESHOLDS_H = (1, 6, 24)


def feedback_mask(n, seed, p):
    """The feedback mask of the test block (seed + 1000), as in the study's runners."""
    return np.random.default_rng(seed + 1000).random(n) < p / 100


def test_hours(fcc, dated):
    """Hours since the first test record, from the time stamps, after checking that the dated file holds the same
    records as fcc_normalized_data.csv; also the days from the first to the last of the 104,000 records."""
    if hashlib.sha256(Path(fcc).read_bytes()).hexdigest() != FCC_SHA256:
        sys.exit("STOP: fcc_normalized_data.csv is not the file used in the paper (data/README.md)")
    z = pd.read_csv(fcc)
    raw = pd.read_csv(dated)
    t = pd.to_datetime(raw.iloc[:, 0], format="mixed", utc=True)
    u = raw.iloc[:, 1:].astype(float)
    if not (t.notna().all() and t.is_monotonic_increasing and t.is_unique):
        sys.exit("STOP: the time stamps are not complete, increasing and unique")
    if not (u.shape == z.shape == (104000, 16) and not u.isna().any().any()):
        sys.exit("STOP: the dated file does not have the 104,000 x 16 values of fcc_normalized_data.csv")
    resid = abs(((u - u.mean()) / u.std(ddof=0)).to_numpy() - z.to_numpy()).max()
    print("max |standardized dated columns - fcc_normalized_data.csv|:", resid)
    if resid >= 1e-9:
        sys.exit("STOP: the dated file does not hold the records of fcc_normalized_data.csv in the same order")
    if (t.diff().dt.total_seconds() / 60).min() != 10:
        sys.exit("STOP: the shortest step between records is not 10 min")
    tt = t.iloc[TEST0:].reset_index(drop=True)
    h = (tt - tt[0]).dt.total_seconds().to_numpy() / 3600
    return z, h, (t.iloc[-1] - t.iloc[0]).total_seconds() / 86400


def load_cells(dirs, y):
    """(base, seed, retention) -> (EMA prediction, persistence) on the test block, nine classical bases."""
    out = {}
    for d in dirs:
        d = Path(d)
        v = np.load(d / "fcc_yte.npy", allow_pickle=False)
        np.testing.assert_allclose(v, y, atol=1e-6, rtol=0)
        for path in sorted(d.glob("fcc_*.npz")):
            prefix, b, s, p = path.stem.split("_")
            if b == "KSF-Net":
                continue
            k = (b, int(s), int(p))
            if k in out:
                sys.exit(f"STOP: cell {k} found twice")
            with np.load(path, allow_pickle=False) as c:
                m = c["mte"].astype(bool)
                if not (np.array_equal(feedback_mask(len(y), int(s), int(p)), m) and np.array_equal(~m, c["eval_mask"])):
                    sys.exit(f"STOP: cell {k} does not have the study's feedback mask")
                out[k] = (c["ema_adaptive"].astype(float), c["persistence"].astype(float))
    if len(out) != 9 * len(SEEDS) * len(LEVELS):
        sys.exit(f"STOP: {len(out)} cells, expected {9 * len(SEEDS) * len(LEVELS)} (nine bases, ten masks, eight levels)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fcc", required=True)
    ap.add_argument("--dated", required=True)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z, h, span = test_hours(a.fcc, a.dated)
    tr = z.Target.to_numpy()[TRAIN]
    y = (z.Target.to_numpy()[TEST0:] - tr.mean()) / tr.std()
    saved = load_cells(a.cache, y)
    panel = pd.read_csv(STATS / "tables" / "panel_skill_fcc.csv").set_index("ret")
    day, nb = fcc_bins(len(y))
    run = np.cumsum(np.r_[False, np.diff(h) > 1 / 6 + 1e-8])                 # no gap of more than 10 min
    segments = {k: np.cumsum(np.r_[False, np.diff(h) > k + 1e-8]) for k in THRESHOLDS_H}
    print("test block:", len(y), "records over", round(float(h[-1]) / 24, 2), "days;",
          ", ".join(f"{int((np.diff(h) > k + 1e-8).sum())} interruptions > {k} h" for k in THRESHOLDS_H))
    bases = sorted({k[0] for k in saved})
    rows, shares = [], {}
    for p in LEVELS:
        totals = {}
        for seed in SEEDS:
            m = feedback_mask(len(y), seed, p)
            idx = np.flatnonzero(m)
            last = np.r_[-1, idx][m.cumsum() - m]                                # newest returned label before t
            started = last >= 0
            lc = np.where(started, last, 0)
            same = started & (run == run[lc])
            cases = {"original": ~m, "excl_pre_only": ~m & started, "continuous": ~m & same}
            for k, v in segments.items():
                within = started & (v == v[lc])
                cases[f"gap_le_{k}h_excl_pre"] = ~m & within
                cases[f"gap_le_{k}h_keep_pre"] = ~m & (within | ~started)
            preds = np.stack([saved[b, seed, p][0] for b in bases])
            persistence = saved[bases[0], seed, p][1]
            avg = ((preds - y) ** 2).mean(axis=0)                               # nine-base mean squared error
            sq0 = (persistence - y) ** 2
            for case, sel in cases.items():
                totals.setdefault(case, []).append((sel.sum(), np.bincount(day, weights=avg * sel, minlength=nb),
                                                    np.bincount(day, weights=sq0 * sel, minlength=nb)))
        n_all, _, x0_all = map(np.array, zip(*totals["original"]))
        n_pre, _, x0_pre = map(np.array, zip(*totals["excl_pre_only"]))
        n_in, _, x0_in = map(np.array, zip(*totals["gap_le_24h_excl_pre"]))   # subset of excl_pre_only
        shares[p] = (100 * np.mean((n_pre - n_in) / n_all),                   # across an interruption > 24 h
                     100 * np.mean((x0_pre.sum(1) - x0_in.sum(1)) / x0_all.sum(1)))
        rng = np.random.default_rng([20261128, p * 1000])                      # the stream of paired_effects.py
        C = cbb_counts(nb, 3, 20000, rng)
        W = replicate_weights(10, 20000, rng, "resample") / 10
        for case, li in totals.items():
            n, x, x0 = map(np.array, zip(*li))
            skill = 1 - x.sum(1) / x0.sum(1)
            boot = ((1 - (C @ x.T) / (C @ x0.T)) * W).sum(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            if case == "original":
                np.testing.assert_allclose(
                    [skill.mean(), lo, hi],
                    panel.loc[p, ["panel_skill", "panel_skill_lo_two", "panel_skill_hi_two"]].astype(float),
                    rtol=0, atol=1e-6)
            rows.append((p, case, n.mean(), 100 * skill.mean(), 100 * lo, 100 * hi))
    out = pd.DataFrame(rows, columns="ret case mean_n skill_pct lo hi".split())
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "fcc_interruptions.csv"), index=False)
    print(out.pivot(index="case", columns="ret", values="skill_pct").round(1).to_string())
    gaps = np.diff(h)
    summary = [("record_span_days", span), ("test_span_days", h[-1] / 24)]
    for k in THRESHOLDS_H:
        g = gaps[gaps > k + 1e-8]
        summary += [(f"interruptions_gt_{k}h", len(g)), (f"interruptions_gt_{k}h_days", g.sum() / 24)]
    for p in LEVELS:
        summary += [(f"across_24h_steps_pct_{p}", shares[p][0]), (f"across_24h_persistence_sse_pct_{p}", shares[p][1])]
    pd.DataFrame(summary, columns=["quantity", "value"], dtype=object).to_csv(
        os.path.join(a.out, "fcc_interruptions_summary.csv"), index=False)
    for q, v in summary:
        print(f"{q:36s} {v:.2f}" if isinstance(v, float) else f"{q:36s} {v}")


if __name__ == "__main__":
    main()
