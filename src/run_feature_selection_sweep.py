#!/usr/bin/env python3
"""Feature-selection sweep on the OBL sparse-lab protocol (2026-06-25).

Tests whether VARIABLE SELECTION (the feature engineering Qin et al. did,
that the all-features benchmark skipped) still helps once OBL correction
is in place -- and whether it restores robustness / interpretability for
the collinear lag/window-expanded feature matrix.

Grid (core phase): 9 feedback environments
  - Dow  : real cadence (regular, L=1, D=1)
  - FCC  : random_uniform retention in {50,30,20,10,5,3,2,1}% (D=0)
x feature-selection method (all + 6 selectors + 2 combos)
x base model (5 classical get all FS methods; KSF-Net runs only at
  fs=all, as the "model with built-in selection" reference)
x seeds {42,52,62}; corrector = single pre-committed ema_adaptive.

Each cell records STATIC and DEPLOYED (base+OBL) R^2 / RMSE / nRMSE (this
study reports RMSE/nRMSE too, not only R^2), the number of features
selected, and the selected-index set (for cross-seed Jaccard stability).

Causality: the selector is fit on X_train[surviving-label rows] only and
never sees the evaluation rows. NET-NEW: touches no canonical CSV, no
paper, no harness. Per-cell CSV checkpoint => resumable.

  python3 src/run_feature_selection_sweep.py --probe       # validate first
  caffeinate -i -s python3 -u src/run_feature_selection_sweep.py --dataset both
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sparse_lab as sl
import feature_selectors as fsel
from arrc import RecursiveResidualCorrector
from oof_residuals import oof_base_residuals
from run_base_model_swap import load_dow, load_fcc
from run_sparse_lab_dow import make_base as make_base_dow, build_masks as masks_dow
from run_sparse_lab_sweep import make_base as make_base_fcc, build_masks as masks_fcc

MODE = "ema_adaptive"
ADJUST_SIGMA = 18.0
CLASSICAL = ["Ridge", "ElasticNet", "RandomForest", "XGBoost", "HistGBDT"]
KSF = "KSF-Net"
FS_DEFAULT = ["all", "corr_topk", "mutual_info", "lasso", "stability",
              "tree_importance", "collinearity_prune", "prune_lasso", "kiv_stability"]
KEY = ["dataset", "fs_method", "base_model", "seed", "param"]


def _nrmse(rmse, y):
    s = float(np.std(y))
    return rmse / s if s > 1e-12 else float("nan")


def _env(dataset):
    """Return (loader, make_base, build_masks, schedule, params, D) for a dataset,
    mirroring the canonical sparse-lab configs."""
    if dataset == "Dow":
        return (load_dow, make_base_dow, masks_dow, "regular", [1], 1)
    return (load_fcc, make_base_fcc, masks_fcc, "random_uniform",
            [50, 30, 20, 10, 5, 3, 2, 1], 0)


def _fit_eval(dataset, make_base, Xtr_m, Xte_m, ytr, yte, tr_idx, base, seed, kiv, D, mte):
    """Fit base on masked surviving-train, then static + ema_adaptive deployed.

    Corrector is calibrated on OUT-OF-FOLD base residuals and both static
    and deployed accuracy are scored on the honest_eval_mask support,
    matching the canonical sparse-lab pipeline (run_sparse_lab_sweep.py). The
    feature selection producing Xtr_m/Xte_m is fixed (fit once on surviving-
    train, as before); the OOF closure re-fits only the base within that fixed
    selected feature space, exactly as the main runner re-fits the base on
    all features. For fs=all this reproduces the canonical CSV to numerical
    precision (same base, masks, OOF and honest scoring).
    """
    n_te = len(yte)
    model = make_base(base, seed, kiv)
    with np.errstate(all="ignore"):
        model.fit(Xtr_m[tr_idx], ytr[tr_idx])
        yb_tr = np.asarray(model.predict(Xtr_m), dtype=float)
        yb_te = np.asarray(model.predict(Xte_m), dtype=float)

        # Calibrate the corrector on out-of-fold base residuals, not
        # in-sample ones; deployment predictions yb_te are unchanged.
        def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv):
            m = make_base(_b, _s, _k)
            m.fit(X_tr, y_tr)
            return np.asarray(m.predict(X_te), dtype=float)
        y_oof, yb_oof = oof_base_residuals(_fp, Xtr_m[tr_idx], ytr[tr_idx], n_splits=5)
        c = RecursiveResidualCorrector(mode=MODE, max_abs_adjust_sigma=ADJUST_SIGMA)
        c.fit(y_oof, yb_oof)
        arrc = sl.sparse_arrc(yb_te, yte, mte, D, c)

    # Score only the genuinely-hidden points (drops self-scored steps at D=0).
    eval_mask = sl.honest_eval_mask(mte, D, n_te)
    yte_e = yte[eval_mask]
    m_stat = sl._metrics(yte_e, yb_te[eval_mask])
    m_dep = sl._metrics(yte_e, arrc[eval_mask])
    return {
        "base_offline_r2": round(float(sl._metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"]), 5),
        "static_r2": round(m_stat["r2"], 5),
        "static_rmse": round(m_stat["rmse"], 5),
        "static_nrmse": round(_nrmse(m_stat["rmse"], yte_e), 5),
        "deployed_r2": round(m_dep["r2"], 5),
        "deployed_rmse": round(m_dep["rmse"], 5),
        "deployed_nrmse": round(_nrmse(m_dep["rmse"], yte_e), 5),
        "ema_alpha": getattr(c, "ema_alpha", np.nan),
    }


def run(args):
    t0 = time.time()
    datasets = ["Dow", "FCC"] if args.dataset == "both" else [args.dataset.capitalize() if args.dataset == "dow" else args.dataset.upper()]
    out_path = args.out
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        done = set(map(tuple, prev[KEY].astype(str).values.tolist()))
        print(f"[resume] {len(done)} rows already in {out_path}", flush=True)
    header_written = os.path.exists(out_path)

    for dataset in datasets:
        loader, make_base, build_masks, schedule, params, D = _env(dataset)
        data = loader()
        if dataset == "Dow":
            Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
        else:
            Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        kiv = data["kiv_indices"]
        n_tr, n_te = len(ytr), len(yte)
        d_feat = Xtr.shape[1]
        print(f"[setup] {dataset} X_train={Xtr.shape} val/test={Xte.shape}", flush=True)

        bases = list(args.bases)
        for seed in args.seeds:
            for param in params:
                mtr, mte = build_masks(schedule, param, n_tr, n_te, seed)
                tr_idx = np.flatnonzero(mtr)
                n_lab = len(tr_idx)
                if n_lab < args.min_labels:
                    print(f"[skip] {dataset} seed{seed} p{param} n_lab={n_lab}<min", flush=True)
                    continue
                Xs, ys = Xtr[tr_idx], ytr[tr_idx]
                for base in bases:
                    fs_methods = ["all"] if base == KSF else list(args.fs_methods)
                    # lasso count for this cell sets the k-budget of the filter methods
                    k_budget = None
                    lasso_mask_cache = None
                    for method in fs_methods:
                        rowkey = (dataset, method, base, str(seed), str(param))
                        if tuple(map(str, rowkey)) in done:
                            continue
                        ct = time.time()
                        try:
                            if base == KSF or method == "all":
                                mask = np.ones(d_feat, dtype=bool)
                            else:
                                if method in fsel.NEEDS_K and k_budget is None:
                                    lasso_mask_cache = fsel.feature_select("lasso", Xs, ys, seed)
                                    k_budget = int(np.clip(int(lasso_mask_cache.sum()), 5, d_feat))
                                if method == "lasso" and lasso_mask_cache is not None:
                                    mask = lasso_mask_cache
                                else:
                                    mask = fsel.feature_select(method, Xs, ys, seed, k=k_budget, kiv=kiv)
                                    if method == "lasso":
                                        lasso_mask_cache = mask
                                        k_budget = k_budget or int(np.clip(int(mask.sum()), 5, d_feat))
                            sel_idx = np.flatnonzero(mask)
                            res = _fit_eval(dataset, make_base, Xtr[:, mask], Xte[:, mask],
                                            ytr, yte, tr_idx, base, seed, kiv, D, mte)
                        except Exception as e:  # noqa: BLE001
                            print(f"[FAIL] {dataset}/{method}/{base}/s{seed}/p{param}: "
                                  f"{type(e).__name__}: {e}", flush=True)
                            continue
                        row = {
                            "dataset": dataset, "fs_method": method, "base_model": base,
                            "seed": seed, "param": param, "n_train_labels": n_lab,
                            "n_features_total": d_feat, "n_selected": int(mask.sum()),
                            **res,
                            "selected_idx": " ".join(map(str, sel_idx.tolist())),
                        }
                        pd.DataFrame([row]).to_csv(out_path, mode="a",
                                                   header=not header_written, index=False)
                        header_written = True
                        done.add(tuple(map(str, rowkey)))
                        print(f"[ok] {dataset}/{method}/{base}/s{seed}/p{param} "
                              f"nsel={int(mask.sum())}/{d_feat} static={res['static_r2']:.3f} "
                              f"dep={res['deployed_r2']:.3f} ({time.time()-ct:.1f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {out_path}", flush=True)


# ------------------------------------------------------------- probe
# Validate the 'all' path reproduces the canonical deployed R^2 from
# model_statistics.json / paper_numbers before trusting FS variants.
# Post-2026-07-10 re-baseline canonical deployed (arrc) R^2 at ema_adaptive.
# Dow at real cadence (D=1, honest_mask no-op) checks the OOF-residual path;
# FCC at 50% retention (D=0, honest_mask active) checks the honest-scoring path.
# Dow values re-baselined 2026-07-10 (assay-event recovery; the old 0.919/0.932/
# 0.929 were bug-era, when 61% of the interpolation artefacts were kept as
# measurements). Read from _rebaseline_2026-07-10/dow_18model_classical.csv.
CANON_ALL_DOW = {  # (dataset, base): deployed R^2, Dow real cadence
    ("Dow", "ElasticNet"): 0.707,
    ("Dow", "HistGBDT"): 0.791,
    ("Dow", "Ridge"): 0.650,
}
CANON_ALL_FCC = {  # (dataset, base): deployed R^2, FCC 50% retention
    ("FCC", "Ridge"): 0.9947,
}


def probe():
    print("=" * 60)
    print("PROBE: fs_method='all' must reproduce canonical deployed R^2")
    print("=" * 60)
    ok = True
    # Dow branch (D=1, honest_mask no-op): validates the OOF-residual path.
    loader, make_base, build_masks, schedule, params, D = _env("Dow")
    data = loader()
    Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    for (ds, base), expect in CANON_ALL_DOW.items():
        seedvals = []
        for seed in (42, 52, 62):
            mtr, mte = build_masks(schedule, 1, n_tr, n_te, seed)
            tr_idx = np.flatnonzero(mtr)
            res = _fit_eval("Dow", make_base, Xtr, Xte, ytr, yte, tr_idx,
                            base, seed, kiv, D, mte)
            seedvals.append(res["deployed_r2"])
        got = float(np.mean(seedvals))
        match = abs(got - expect) <= 0.004
        ok = ok and match
        print(f"  [{'OK' if match else 'FAIL'}] {ds}/{base}: expect {expect:.3f} got {got:.4f}")
    # FCC branch (D=0, honest_mask active): validates the honest-scoring path.
    loader, make_base, build_masks, schedule, params, D = _env("FCC")
    data = loader()
    Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    for (ds, base), expect in CANON_ALL_FCC.items():
        seedvals = []
        for seed in (42, 52, 62):
            mtr, mte = build_masks(schedule, 50, n_tr, n_te, seed)
            tr_idx = np.flatnonzero(mtr)
            res = _fit_eval("FCC", make_base, Xtr, Xte, ytr, yte, tr_idx,
                            base, seed, kiv, D, mte)
            seedvals.append(res["deployed_r2"])
        got = float(np.mean(seedvals))
        match = abs(got - expect) <= 0.004
        ok = ok and match
        print(f"  [{'OK' if match else 'FAIL'}] {ds}/{base} (50%): expect {expect:.4f} got {got:.4f}")
    print(f"\nPROBE {'PASS' if ok else 'FAIL'}\n")
    return ok


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["dow", "fcc", "both"], default="both")
    p.add_argument("--bases", nargs="+", default=CLASSICAL + [KSF])
    p.add_argument("--fs-methods", nargs="+", default=FS_DEFAULT)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--min-labels", type=int, default=60)
    p.add_argument("--out", default="results/sparse_lab/feature_selection/fs_sweep.csv")
    p.add_argument("--probe", action="store_true", help="run the canonical-all probe and exit")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.probe:
        raise SystemExit(0 if probe() else 1)
    run(a)
