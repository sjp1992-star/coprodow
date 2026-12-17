#!/usr/bin/env python3
"""Constant-gain extension, classical bases (Dow real cadence + FCC random masks).

Replicates the cell loop of src/run_sparse_lab_dow.py (regular, L=1, D=1) and
src/run_sparse_lab_sweep.py (random_uniform, D=0) by calling the study's functions
(make_base, build_masks, load_dow/load_fcc, oof_base_residuals, RecursiveResidualCorrector,
sparse_lab) from src/ unchanged, and adds constant-K OBL and
persistence skill.  Writes only to --out and --cache.

usage: ext_classical.py dow|fcc [--src src] --out <csv> --cache <dir>
                        [--bases ...] [--seeds ...] [--retention ...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402

CLASSICAL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
             "XGBoost", "HistGBDT", "KSF-Net"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--src", default="src", help="the study code")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bases", nargs="+", default=CLASSICAL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--retention", nargs="+", type=float, default=[50, 30, 20, 10, 5, 3, 2, 1])
    ap.add_argument("--skip-from", nargs="*", default=[], help="other result CSVs whose cells count as done")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    from oof_residuals import oof_base_residuals
    if a.process == "dow":
        import run_sparse_lab_dow as runner
        from run_base_model_swap import load_dow
        data = load_dow(identification="certified", remove_y_spikes=True)
        Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
        specs = [("regular", 1)]
        D = 1
        min_labels = 60
    else:
        import run_sparse_lab_sweep as runner
        from run_base_model_swap import load_fcc
        data = load_fcc()
        Xtr, Xte, ytr, yte = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        specs = [("random_uniform", float(p)) for p in a.retention]
        D = 0
        min_labels = 60
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    os.makedirs(a.cache, exist_ok=True)
    np.save(os.path.join(a.cache, f"{a.process}_yte.npy"), yte)
    print(f"[setup] {a.process} train={n_tr} deploy={n_te} bases={a.bases} seeds={a.seeds} specs={specs}",
          flush=True)

    done = set()
    for src_csv in [a.out] + list(a.skip_from):
        if os.path.exists(src_csv):
            prev = pd.read_csv(src_csv)
            done |= set(map(tuple, prev[["base_model", "seed", "param"]].drop_duplicates().values.tolist()))
    header = os.path.exists(a.out)
    t0 = time.time()
    cells = [(b, s, sc, p) for s in a.seeds for b in a.bases for (sc, p) in specs]
    for ci, (base, seed, schedule, param) in enumerate(cells, 1):
        tag = f"{a.process}/{base}/seed{seed}/{schedule}/{param}"
        if (base, seed, param) in done:
            print(f"[skip {ci}/{len(cells)}] {tag} done", flush=True)
            continue
        mtr, mte = runner.build_masks(schedule, param, n_tr, n_te, seed)
        tr_idx = np.flatnonzero(mtr)
        n_lab = len(tr_idx)
        if n_lab < min_labels:
            print(f"[skip {ci}/{len(cells)}] {tag} n_lab={n_lab}", flush=True)
            continue
        ct = time.time()
        try:
            with np.errstate(all="ignore"):
                if a.process == "dow":
                    model = runner.make_base(base, seed, kiv)
                else:
                    model = runner.make_base(base, seed, kiv, deep_epochs=80)
                model.fit(Xtr[tr_idx], ytr[tr_idx])
                yb_tr = np.asarray(model.predict(Xtr), dtype=float)
                yb_te = np.asarray(model.predict(Xte), dtype=float)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True)
            continue
        prior = float(ytr[tr_idx][-1])
        base_offline_r2 = float(sl._metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"])

        def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv):
            if a.process == "dow":
                m = runner.make_base(_b, _s, _k)
            else:
                m = runner.make_base(_b, _s, _k, deep_epochs=80)
            m.fit(X_tr, y_tr)
            return m.predict(X_te)
        with np.errstate(all="ignore"):
            y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)
        correctors = ec.fit_correctors(RecursiveResidualCorrector, y_oof, yb_oof)
        keys = {"process": a.process, "base_model": base, "seed": seed, "schedule": schedule,
                "param": param, "n_train_labels": n_lab, "n_oof": int(len(y_oof)),
                "base_offline_r2": round(base_offline_r2, 5)}
        rows, preds, ev = ec.evaluate(sl, yb_te, yte, mte, D, correctors, prior, keys)
        np.savez_compressed(os.path.join(a.cache, f"{a.process}_{base}_{seed}_{param:g}.npz"),
                            mte=mte, eval_mask=ev, oof_resid=(y_oof - yb_oof).astype(np.float32),
                            prior=prior, **preds)
        pd.DataFrame(rows).to_csv(a.out, mode="a", header=not header, index=False)
        header = True
        ema = [r for r in rows if r["mode"] == "ema_adaptive"][0]
        k83 = [r for r in rows if r["mode"] == "obl_constK_0.83"][0]
        print(f"[ok {ci}/{len(cells)}] {tag} n_lab={n_lab} static={ema['base_test_r2']:.3f} "
              f"emaA={ema['arrc_r2']:.4f}(a={ema['ema_alpha']:.2f}) K.83={k83['arrc_r2']:.4f} "
              f"pers={ema['persistence_r2']:.4f} ({time.time()-ct:.1f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
