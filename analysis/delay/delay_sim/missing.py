"""Clustered and process-dependent missingness on FCC.

Arm A (feedback channel only): the base model and the corrector calibration are
the released cell (trained on the Bernoulli mask); only the deployment mask is
replaced by a non-random one at the same retention.  Cheap: cached predictions.
Arm B (training and feedback): both the training mask and the deployment mask
follow the mechanism; the base is refit (cached under its own tag).

Both arms score every test step (the engine never lets a sample inform its own
prediction), and report the released Bernoulli mask on the same scoring as the
paired reference.

usage (from the package root, with PYTHONPATH=analysis/delay):
  python -m delay_sim.missing armA --cache DIR --out CSV
  python -m delay_sim.missing cacheB --cache DIR --bases ... --retention 10 2
  python -m delay_sim.missing armB --cache DIR --out CSV
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # package root (analysis/delay/delay_sim/..)
for _p in (os.path.join(PKG, "src"), os.path.dirname(HERE)):    # the study code; this package
    if _p not in sys.path:
        sys.path.insert(0, _p)

from delay_sim import evaluate as EV  # noqa: E402
from delay_sim import masks as M  # noqa: E402
from delay_sim import sweep as SW  # noqa: E402
from delay_sim import cache_cells as CC  # noqa: E402

VARIANTS = ("arrival", "decay_arrival", "kalman_ou")
COND0 = [dict(id=200, name="fixed_0h", kind="fixed", hours=0.0)]
ARM_B_MECHS = ["clustered_off12h", "clustered_off48h", "mnar_high_b0.5", "mnar_high_b1.0"]
TOP5 = ["Lasso", "ElasticNet", "Ridge", "Huber", "XGBoost"]


def _rows(cell, stream, mte, seed, tag, arm, base, param):
    rows = EV.evaluate_cell("fcc", cell, stream, COND0, variants=VARIANTS, cell_seed=seed,
                            mte_override=mte, score_mode="full")
    idx = np.flatnonzero(mte)
    g = np.diff(idx) / 6.0
    for r in rows:
        r.update(arm=arm, mechanism=tag, base=base, seed=seed, param=param,
                 realised_retention=round(float(mte.mean()), 5),
                 gap_mean_h=round(float(g.mean()), 3), gap_p95_h=round(float(np.percentile(g, 95)), 3),
                 sampled_y_mean=round(float(stream["yte"][mte].mean()), 4))
    return rows


def arm_a(a):
    stream = dict(np.load(os.path.join(a.cache, "fcc_stream.npz")))
    yte = stream["yte"]
    files = sorted(f for f in glob.glob(os.path.join(a.cache, "fcc_random_uniform_*.npz"))
                   if not f.endswith(".tmp.npz"))
    done = set()
    for path in [a.out] + list(a.done_from or []):
        if os.path.exists(path):
            prev = pd.read_csv(path, usecols=["base", "seed", "param", "arm"])
            done |= set(map(tuple, prev[prev.arm == "A"][["base", "seed", "param"]].drop_duplicates().values.tolist()))
    header = not os.path.exists(a.out)
    todo = []
    for f in files:
        _, sched, param, base, seed = SW.parse_cell_name(f)
        if (base, seed, param) not in done:
            todo.append(f)
    if a.shard:                       # "K/N": every N-th remaining cell, starting at K (parallel runs)
        k, n = map(int, a.shard.split("/"))
        todo = todo[k::n]
    for f in todo:
        _, sched, param, base, seed = SW.parse_cell_name(f)
        cell = dict(np.load(f))
        rows = _rows(cell, stream, cell["mte"].astype(bool), seed, "bernoulli", "A", base, param)
        for mech in ARM_B_MECHS:          # the 2 mechanisms x 2 strengths of the plan
            mte = M.make_mask(mech, len(yte), param / 100.0, seed + 1000, yte)
            rows += _rows(cell, stream, mte, seed, mech, "A", base, param)
        pd.DataFrame(rows).to_csv(a.out, mode="a", header=header, index=False)
        header = False
        print(f"[A] {base} s{seed} {param:g}", flush=True)


def cache_b(a):
    runner, D = CC.load_process("fcc")
    n_tr, n_te = len(D["ytr"]), len(D["yte"])
    t0 = time.time()
    for param in a.retention:
        for mech in ARM_B_MECHS:
            for seed in a.seeds:
                mtr = M.make_mask(mech, n_tr, param / 100.0, seed, D["ytr"])
                mte = M.make_mask(mech, n_te, param / 100.0, seed + 1000, D["yte"])
                for base in a.bases:
                    path = CC.cell_path(a.cache, "fcc", base, seed, "nonrandom", param, tag=mech)
                    if os.path.exists(path):
                        continue
                    if (time.time() - t0) / 60 > a.max_minutes:
                        print("[stop] budget", flush=True)
                        return 3
                    ct = time.time()
                    out = CC.fit_cell("fcc", runner, D, base, seed, "nonrandom", param,
                                      mask_override=(mtr, mte))
                    tmp = path + ".tmp.npz"
                    np.savez(tmp, **out)
                    os.replace(tmp, path)
                    print(f"[B cache] {mech} {base} s{seed} {param:g} n_lab={out['mtr_n']} "
                          f"({time.time()-ct:.1f}s)", flush=True)
    return 0


def arm_b(a):
    """Resumable: appends one block of rows per cached arm-B cell, skips cells already in a.out."""
    stream = dict(np.load(os.path.join(a.cache, "fcc_stream.npz")))
    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        done = set(map(tuple, prev[["mechanism", "base", "seed", "param"]].drop_duplicates().values.tolist()))
    n = 0
    for f in sorted(glob.glob(os.path.join(a.cache, "fcc_nonrandom_*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        b = os.path.basename(f)[:-4].split("_")
        seed, base, param = int(b[-1]), b[-2], float(b[-3])
        mech = "_".join(b[2:-3])
        if (mech, base, seed, param) in done:
            continue
        ct = time.time()
        cell = dict(np.load(f))
        rows = _rows(cell, stream, cell["mte"].astype(bool), seed, mech, "B", base, param)
        pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
        n += len(rows)
        print(f"[B] {mech} {base} s{seed} {param:g}: {len(rows)} rows ({time.time()-ct:.1f}s)", flush=True)
    print(f"[B] {n} new rows -> {a.out}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["armA", "cacheB", "armB"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bases", nargs="+", default=TOP5)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--retention", nargs="+", type=float, default=[10, 2])
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--shard", default=None, help="armA only: K/N, run every N-th remaining cell from K")
    ap.add_argument("--done-from", nargs="*", default=None, help="armA only: more CSVs whose cells count as done")
    a = ap.parse_args(argv)
    if a.what == "armA":
        return arm_a(a)
    if a.what == "cacheB":
        return cache_b(a)
    return arm_b(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
