"""Run the timing sweep over cached cells.

usage (from the package root, with PYTHONPATH=analysis/delay):
  python -m delay_sim.sweep dow --cache DIR --out CSV [--reps 5]
  python -m delay_sim.sweep fcc --cache DIR --out CSV [--retention ...] [--reps 3]
Resumable: cells already present in CSV are skipped.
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
from delay_sim import conditions as C  # noqa: E402


def parse_cell_name(path):
    b = os.path.basename(path)[:-4].split("_")
    # {process}_{schedule...}_{param}_{base}_{seed}; schedule may contain '_'
    process, seed, base, param = b[0], int(b[-1]), b[-2], float(b[-3])
    schedule = "_".join(b[1:-3])
    return process, schedule, param, base, seed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--schedule", default=None, help="only cells of this schedule tag")
    ap.add_argument("--retention", nargs="*", type=float, default=None)
    ap.add_argument("--variants", nargs="+", default=["arrival", "sampled", "newest", "closedloop",
                                                       "closedloop_k1", "naive_arrival", "ema_dcal"])
    a = ap.parse_args(argv)
    stream = dict(np.load(os.path.join(a.cache, f"{a.process}_stream.npz")))
    conds = C.dow_conditions() if a.process == "dow" else C.fcc_conditions()
    sched = a.schedule or ("regular" if a.process == "dow" else "random_uniform")
    files = sorted(glob.glob(os.path.join(a.cache, f"{a.process}_{sched}_*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out, usecols=["base", "seed", "param"])
        done = set(map(tuple, prev.drop_duplicates().values.tolist()))
    header = not os.path.exists(a.out)
    t0 = time.time()
    for f in files:
        process, schedule, param, base, seed = parse_cell_name(f)
        if schedule != sched:
            continue
        if a.retention and param not in a.retention:
            continue
        if (base, seed, param) in done:
            continue
        cell = dict(np.load(f))
        ct = time.time()
        rows = EV.evaluate_cell(a.process, cell, stream, conds, variants=tuple(a.variants),
                                n_rep=a.reps, cell_seed=seed)
        df = pd.DataFrame(rows)
        df.insert(0, "param", param)
        df.insert(0, "schedule", schedule)
        df.insert(0, "seed", seed)
        df.insert(0, "base", base)
        df.insert(0, "process", process)
        df.to_csv(a.out, mode="a", header=header, index=False)
        header = False
        print(f"[ok] {process} {base} s{seed} {schedule} {param:g}: {len(df)} rows "
              f"({time.time()-ct:.1f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
