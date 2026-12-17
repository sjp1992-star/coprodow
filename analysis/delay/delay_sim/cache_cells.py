"""Fit each cell of the study once and cache what the timing experiments need.

For one (process, base, seed, schedule, param) cell this replicates the released
runner's cell loop exactly (run_sparse_lab_dow.py for Dow, run_sparse_lab_sweep.py
for FCC: same build_masks, make_base, fit on the surviving training labels,
oof_base_residuals with five folds, prior = last surviving training label) and
stores, per cell, an .npz with

  yb_te      base prediction on the whole deployment stream (float64)
  mte        released deployment lab mask (which steps / assays are sampled)
  tr_idx     training label positions (for time stamps of the OOF series)
  oof_pos    positions inside tr_idx covered by the OOF series
  y_oof, yb_oof   the OOF series the corrector is calibrated on
  prior, base_offline_r2

Delays never touch training: the base is fit offline on all surviving labels, and
the corrector is calibrated on OOF residuals, so one cache serves every timing
condition.  Masks that depend on the process are passed in by the caller
through `mask_override` and are cached under their own tag.

usage (from the package root, with PYTHONPATH=analysis/delay):
  python -m delay_sim.cache_cells dow --cache DIR [--bases ...] [--seeds ...]
  python -m delay_sim.cache_cells fcc --cache DIR --retention 50 10 2 1 [...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # package root (analysis/delay/delay_sim/..)
for _p in (os.path.join(PKG, "src"), os.path.dirname(HERE)):    # the study code; this package
    if _p not in sys.path:
        sys.path.insert(0, _p)

DOW_BASES = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
             "XGBoost", "HistGBDT", "KSF-Net"]
FCC_BASES = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
             "XGBoost", "HistGBDT"]


def oof_covered_positions(n: int, n_splits: int = 5, min_fold: int = 40) -> np.ndarray:
    """Positions covered by oof_residuals.oof_base_residuals (same arithmetic)."""
    k = int(n_splits)
    while k > 1 and n // (k + 1) < min_fold:
        k -= 1
    if k < 2:
        cut = max(min_fold, int(0.7 * n))
        if n - cut < 5:
            return np.arange(n)
        return np.arange(cut, n)
    fold = n // (k + 1)
    return np.arange(fold, n)


def load_process(process: str):
    from run_base_model_swap import load_dow, load_fcc
    if process == "dow":
        import run_sparse_lab_dow as runner
        d = load_dow(identification="certified", remove_y_spikes=True)
        return runner, dict(Xtr=d["X_train"], Xte=d["X_val"], ytr=d["y_train"], yte=d["y_val"],
                            ttr=d["t_train"], tte=d["t_val"], kiv=d["kiv_indices"])
    import run_sparse_lab_sweep as runner
    d = load_fcc()
    n_tr, n_te = len(d["y_train"]), len(d["y_test"])
    return runner, dict(Xtr=d["X_train"], Xte=d["X_test"], ytr=d["y_train"], yte=d["y_test"],
                        ttr=np.arange(n_tr, dtype=float), tte=np.arange(n_te, dtype=float),
                        kiv=d["kiv_indices"])


def cell_path(cache, process, base, seed, schedule, param, tag=""):
    t = f"_{tag}" if tag else ""
    return os.path.join(cache, f"{process}_{schedule}{t}_{param:g}_{base}_{seed}.npz")


def fit_cell(process, runner, D, base, seed, schedule, param, mask_override=None):
    from oof_residuals import oof_base_residuals
    import sparse_lab as sl
    Xtr, Xte, ytr, yte, kiv = D["Xtr"], D["Xte"], D["ytr"], D["yte"], D["kiv"]
    n_tr, n_te = len(ytr), len(yte)
    if mask_override is None:
        mtr, mte = runner.build_masks(schedule, param, n_tr, n_te, seed)
    else:
        mtr, mte = mask_override
    tr_idx = np.flatnonzero(mtr)

    def mk():
        if process == "dow":
            return runner.make_base(base, seed, kiv)
        return runner.make_base(base, seed, kiv, deep_epochs=80)

    with np.errstate(all="ignore"):
        model = mk()
        model.fit(Xtr[tr_idx], ytr[tr_idx])
        yb_trl = np.asarray(model.predict(Xtr[tr_idx]), dtype=float)
        yb_te = np.asarray(model.predict(Xte), dtype=float)

    def _fp(X_tr, y_tr, X_te):
        m = mk()
        m.fit(X_tr, y_tr)
        return m.predict(X_te)
    with np.errstate(all="ignore"):
        y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)
    oof_pos = oof_covered_positions(len(tr_idx))
    assert len(oof_pos) == len(y_oof), (len(oof_pos), len(y_oof))
    assert np.array_equal(ytr[tr_idx][oof_pos], y_oof)
    return dict(yb_te=yb_te, mte=mte, mtr_n=int(len(tr_idx)), tr_idx=tr_idx, oof_pos=oof_pos,
                y_oof=np.asarray(y_oof, float), yb_oof=np.asarray(yb_oof, float),
                prior=float(ytr[tr_idx][-1]),
                base_offline_r2=float(sl._metrics(ytr[tr_idx], yb_trl)["r2"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bases", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--retention", nargs="+", type=float, default=[50, 30, 20, 10, 5, 3, 2, 1])
    ap.add_argument("--max-minutes", type=float, default=110.0,
                    help="stop cleanly after this many minutes; a new run resumes")
    a = ap.parse_args(argv)
    bases = a.bases or (DOW_BASES if a.process == "dow" else FCC_BASES)
    os.makedirs(a.cache, exist_ok=True)
    runner, D = load_process(a.process)
    np.savez(os.path.join(a.cache, f"{a.process}_stream.npz"), yte=D["yte"], tte=D["tte"],
             ttr=D["ttr"], ytr=D["ytr"])
    if a.process == "dow":
        specs = [("regular", 1)]
    else:
        specs = [("random_uniform", float(p)) for p in a.retention]
    t0 = time.time()
    cells = [(sc, p, b, s) for (sc, p) in specs for s in a.seeds for b in bases]
    for ci, (schedule, param, base, seed) in enumerate(cells, 1):
        path = cell_path(a.cache, a.process, base, seed, schedule, param)
        if os.path.exists(path):
            continue
        if (time.time() - t0) / 60.0 > a.max_minutes:
            print(f"[stop] time budget reached at cell {ci}/{len(cells)}", flush=True)
            return 3
        ct = time.time()
        out = fit_cell(a.process, runner, D, base, seed, schedule, param)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, path)
        print(f"[ok {ci}/{len(cells)}] {a.process} {base} s{seed} {schedule} {param:g} "
              f"n_lab={out['mtr_n']} ({time.time()-ct:.1f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
