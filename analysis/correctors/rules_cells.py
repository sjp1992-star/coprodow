#!/usr/bin/env python3
"""Cell runner: fit the study's cells once and cache what every correction rule needs.

Replicates the cell loop of src/run_sparse_lab_sweep.py (FCC, random_uniform masks,
D = 0) and src/run_sparse_lab_dow.py (Dow, regular L = 1, D = 1) by calling the
study's functions (make_base, build_masks, load_fcc/load_dow, oof_base_residuals,
RecursiveResidualCorrector, sparse_lab) unchanged, and stores per cell:

  yb_te   base prediction on the deployment axis (float64)
  mte     deployment feedback mask;  tr_idx  surviving training-label indices
  y_oof, yb_oof   the out-of-fold series the corrector is calibrated on
                  (its training indices are tr_idx[-n_oof:]; the OOF scheme
                  always covers a suffix of the surviving labels)
  prior   last surviving training label (canonical persistence prior)
  canon_* the canonical ema_adaptive / persistence numbers, for the check
          against the result CSVs

Resumable: a cell whose npz exists is skipped.  --max-minutes stops cleanly
after the given time; run again to continue.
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
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")   # the study code; HERE: this folder
sys.path[:0] = [p for p in (SRC, HERE) if p not in sys.path]

import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402
from oof_residuals import oof_base_residuals  # noqa: E402

CLASSICAL9 = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
              "XGBoost", "HistGBDT"]
ADJUST_SIGMA = 18.0


def cell_path(cache, process, base, seed, param):
    return os.path.join(cache, process, f"{process}_{base}_{seed}_{param:g}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bases", nargs="+", default=CLASSICAL9 + ["KSF-Net"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--retention", nargs="+", type=float, default=[50, 30, 20, 10, 5, 3, 2, 1])
    ap.add_argument("--order", choices=["level", "base"], default="level",
                    help="level: sparse levels first (fast cells first)")
    ap.add_argument("--max-minutes", type=float, default=110.0)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.cache, a.process), exist_ok=True)
    meta_path = os.path.join(a.cache, a.process, f"{a.process}_meta.npz")
    if a.process == "dow":
        import run_sparse_lab_dow as runner
        from run_base_model_swap import load_dow
        data = load_dow(identification="certified", remove_y_spikes=True)
        Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
        specs = [("regular", 1)]
        D = 1
        if not os.path.exists(meta_path):
            np.savez_compressed(meta_path, ytr=ytr, yte=yte, t_train=data["t_train"],
                                t_val=data["t_val"])
    else:
        import run_sparse_lab_sweep as runner
        from run_base_model_swap import load_fcc
        data = load_fcc()
        Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        lv = sorted(a.retention) if a.order == "level" else list(a.retention)
        specs = [("random_uniform", float(p)) for p in lv]
        D = 0
        if not os.path.exists(meta_path):
            np.savez_compressed(meta_path, ytr=ytr, yte=yte, n_val=len(data["y_val"]))
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    if a.order == "level":
        cells = [(b, s, sc, p) for (sc, p) in specs for s in a.seeds for b in a.bases]
    else:
        cells = [(b, s, sc, p) for b in a.bases for s in a.seeds for (sc, p) in specs]
    t_start = time.time()
    print(f"[setup] {a.process} train={n_tr} deploy={n_te} cells={len(cells)}", flush=True)
    n_done = 0
    for ci, (base, seed, schedule, param) in enumerate(cells, 1):
        path = cell_path(a.cache, a.process, base, seed, param)
        if os.path.exists(path):
            continue
        if (time.time() - t_start) / 60.0 > a.max_minutes:
            print(f"[stop] time budget reached after {n_done} new cells; rerun to continue", flush=True)
            return 3
        mtr, mte = runner.build_masks(schedule, param, n_tr, n_te, seed)
        tr_idx = np.flatnonzero(mtr)
        if len(tr_idx) < 60:
            print(f"[skip] {base}/{seed}/{param} n_lab={len(tr_idx)}", flush=True)
            continue
        ct = time.time()
        try:
            with np.errstate(all="ignore"):
                if a.process == "dow":
                    model = runner.make_base(base, seed, kiv)
                else:
                    model = runner.make_base(base, seed, kiv, deep_epochs=80)
                model.fit(Xtr[tr_idx], ytr[tr_idx])
                yb_te = np.asarray(model.predict(Xte), dtype=float)

                def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv):
                    if a.process == "dow":
                        m = runner.make_base(_b, _s, _k)
                    else:
                        m = runner.make_base(_b, _s, _k, deep_epochs=80)
                    m.fit(X_tr, y_tr)
                    return m.predict(X_te)
                y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL {ci}/{len(cells)}] {base}/{seed}/{param}: {type(e).__name__}: {e}", flush=True)
            continue
        prior = float(ytr[tr_idx][-1])
        c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=ADJUST_SIGMA)
        c.fit(y_oof, yb_oof)
        ev = sl.honest_eval_mask(mte, D, n_te)
        arrc = sl.sparse_arrc(yb_te, yte, mte, D, c)
        pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
        r2_a = sl._metrics(yte[ev], arrc[ev])["r2"]
        r2_p = sl._metrics(yte[ev], pers[ev])["r2"]
        r2_b = sl._metrics(yte[ev], yb_te[ev])["r2"]
        np.savez_compressed(path, yb_te=yb_te, mte=mte, tr_idx=tr_idx.astype(np.int32),
                            y_oof=np.asarray(y_oof, float), yb_oof=np.asarray(yb_oof, float),
                            prior=prior, D=D, canon_alpha=c.ema_alpha, canon_r0=c.r0_,
                            canon_resid_std=c.resid_std_, canon_arrc_r2=r2_a,
                            canon_pers_r2=r2_p, canon_base_r2=r2_b)
        n_done += 1
        print(f"[ok {ci}/{len(cells)}] {a.process}/{base}/seed{seed}/{param:g} n_lab={len(tr_idx)} "
              f"n_oof={len(y_oof)} static={r2_b:.4f} emaA={r2_a:.5f}(a={c.ema_alpha:.2f}) "
              f"pers={r2_p:.5f} ({time.time()-ct:.1f}s)", flush=True)
    print(f"[done] {n_done} new cells in {(time.time()-t_start)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
