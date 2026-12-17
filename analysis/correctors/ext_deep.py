#!/usr/bin/env python3
"""Constant-gain extension, deep + recurrent bases (torch-first, sklearn-free).

Replicates the cell loops of src/run_sparse_lab_dow_deep.py (real cadence, D=1) and
src/run_sparse_lab_deep.py (FCC random masks, D=0) using their own module-level helpers
(numpy_dow / to_chrono / zscore / DEEP_CLS / TUNED, load_fcc_numpy / fit_deep / build_masks)
from src/ unchanged, and adds constant-K OBL and persistence skill.
Writes only to --out and --cache.

usage: ext_deep.py dow|fcc [--src src] --out <csv> --cache <dir> [...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np
import torch  # noqa: F401  (torch before anything else, as the study's runners do)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402

DEEP = ["DLinear", "TSMixer", "PatchTST", "Transformer", "iTransformer", "LSTM", "BiLSTM", "GRU"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=["dow", "fcc"])
    ap.add_argument("--src", default="src", help="the study code")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bases", nargs="+", default=DEEP)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--retention", nargs="+", type=float, default=[50, 30, 20, 10, 5, 3, 2, 1])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--recurrent-fcc-hparams", action="store_true",
                    help="Dow only: give LSTM/BiLSTM/GRU the FCC-Optuna configs (as run_sparse_lab_deep.py does) "
                         "instead of the hand-picked defaults in run_sparse_lab_dow_deep.TUNED")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import pandas as pd
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    from oof_residuals import oof_base_residuals
    os.makedirs(a.cache, exist_ok=True)

    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        done = set(map(tuple, prev[["base_model", "seed", "param"]].drop_duplicates().values.tolist()))
    header = os.path.exists(a.out)
    t0 = time.time()

    if a.process == "dow":
        import run_sparse_lab_dow_deep as rdd
        if a.recurrent_fcc_hparams:
            import json as _json
            _hp = os.path.join(a.src, "..", "results", "sparse_lab", "tuned", "fcc_deep_hparams.json")
            for _m, _v in _json.load(open(_hp)).items():
                if _m in ("LSTM", "BiLSTM", "GRU"):
                    rdd.TUNED[_m] = dict(_v["params"])
            print("[override] Dow recurrent nets use FCC-Optuna configs:", {m: rdd.TUNED[m] for m in ("LSTM", "BiLSTM", "GRU")}, flush=True)
        Xtr_raw, Xva_raw, ytr, yva = rdd.numpy_dow()
        Xtr, Xva = rdd.zscore(rdd.to_chrono(Xtr_raw), rdd.to_chrono(Xva_raw))
        n_tr, n_te = len(ytr), len(yva)
        np.save(os.path.join(a.cache, "dowdeep_yte.npy"), yva)
        mte = sl.make_lab_schedule(n_te, 1, "regular")
        D = 1
        prior = float(ytr[-1])
        cells = [(b, s) for s in a.seeds for b in a.bases]
        for ci, (base, seed) in enumerate(cells, 1):
            tag = f"dow/{base}/seed{seed}"
            if (base, seed, 1) in done:
                print(f"[skip {ci}/{len(cells)}] {tag} done", flush=True)
                continue
            ct = time.time()
            try:
                torch.manual_seed(seed)
                split = max(1, int(0.85 * n_tr))
                model = rdd.DEEP_CLS[base](seed=seed, max_epochs=a.epochs, patience=30,
                                           scale_y=True, **rdd.TUNED.get(base, {}))
                model.fit(Xtr[:split], ytr[:split], Xtr[split:], ytr[split:],
                          seq_len=rdd.SEQ_LEN, n_features=rdd.N_FEAT)
                yb_tr = np.asarray(model.predict(Xtr), dtype=float)
                yb_te = np.asarray(model.predict(Xva), dtype=float)
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True)
                continue
            y_oof, yb_oof = ytr[split:], yb_tr[split:]
            if len(y_oof) < 5:
                y_oof, yb_oof = ytr, yb_tr
            correctors = ec.fit_correctors(RecursiveResidualCorrector, y_oof, yb_oof)
            keys = {"process": "dow", "base_model": base, "seed": seed, "schedule": "regular",
                    "param": 1, "n_train_labels": n_tr, "n_oof": int(len(y_oof)),
                    "base_offline_r2": round(float(sl._metrics(ytr, yb_tr)["r2"]), 5)}
            rows, preds, ev = ec.evaluate(sl, yb_te, yva, mte, D, correctors, prior, keys)
            np.savez_compressed(os.path.join(a.cache, f"dow_{base}_{seed}_1.npz"), mte=mte, eval_mask=ev,
                                oof_resid=(y_oof - yb_oof).astype(np.float32), prior=prior, **preds)
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not header, index=False)
            header = True
            ema = [r for r in rows if r["mode"] == "ema_adaptive"][0]
            k83 = [r for r in rows if r["mode"] == "obl_constK_0.83"][0]
            print(f"[ok {ci}/{len(cells)}] {tag} static={ema['base_test_r2']:.3f} emaA={ema['arrc_r2']:.4f}"
                  f"(a={ema['ema_alpha']:.2f}) K.83={k83['arrc_r2']:.4f} pers={ema['persistence_r2']:.4f} "
                  f"({time.time()-ct:.0f}s)", flush=True)
    else:
        import run_sparse_lab_deep as rdeep
        Xtr, Xva, Xte, ytr, yva, yte = rdeep.load_fcc_numpy()
        n_tr, n_te = len(ytr), len(yte)
        np.save(os.path.join(a.cache, "fccdeep_yte.npy"), yte)
        D = 0
        min_labels = 120
        cells = [(b, s, float(p)) for s in a.seeds for b in a.bases for p in a.retention]
        for ci, (base, seed, param) in enumerate(cells, 1):
            tag = f"fcc/{base}/seed{seed}/random_uniform/{param}"
            if (base, seed, param) in done:
                print(f"[skip {ci}/{len(cells)}] {tag} done", flush=True)
                continue
            mtr, mte = rdeep.build_masks("random_uniform", param, n_tr, n_te, seed)
            tr_idx = np.flatnonzero(mtr)
            n_lab = len(tr_idx)
            if n_lab < min_labels:
                print(f"[skip {ci}/{len(cells)}] {tag} n_lab={n_lab}", flush=True)
                continue
            ct = time.time()
            try:
                model = rdeep.fit_deep(base, Xtr[tr_idx], ytr[tr_idx], seed, a.epochs, Xva, yva)
                yb_tr = np.asarray(model.predict(Xtr), float)
                yb_te = np.asarray(model.predict(Xte), float)
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True)
                continue
            prior = float(ytr[tr_idx][-1])

            def _fp_deep(X_tr, y_tr, X_te, _b=base, _s=seed, _e=a.epochs):
                return rdeep.fit_deep(_b, X_tr, y_tr, _s, _e, Xva, yva).predict(X_te)
            try:
                with np.errstate(all="ignore"):
                    y_oof, yb_oof = oof_base_residuals(_fp_deep, Xtr[tr_idx], ytr[tr_idx], n_splits=1)
            except Exception as e:  # noqa: BLE001
                print(f"[oof-fallback {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True)
                y_oof, yb_oof = ytr[tr_idx], yb_tr[tr_idx]
            correctors = ec.fit_correctors(RecursiveResidualCorrector, y_oof, yb_oof)
            keys = {"process": "fcc", "base_model": base, "seed": seed, "schedule": "random_uniform",
                    "param": param, "n_train_labels": n_lab, "n_oof": int(len(y_oof)),
                    "base_offline_r2": round(float(sl._metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"]), 5)}
            rows, preds, ev = ec.evaluate(sl, yb_te, yte, mte, D, correctors, prior, keys)
            np.savez_compressed(os.path.join(a.cache, f"fcc_{base}_{seed}_{param:g}.npz"), mte=mte,
                                eval_mask=ev, oof_resid=(y_oof - yb_oof).astype(np.float32), prior=prior,
                                **preds)
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not header, index=False)
            header = True
            ema = [r for r in rows if r["mode"] == "ema_adaptive"][0]
            k83 = [r for r in rows if r["mode"] == "obl_constK_0.83"][0]
            print(f"[ok {ci}/{len(cells)}] {tag} n_lab={n_lab} static={ema['base_test_r2']:.3f} "
                  f"emaA={ema['arrc_r2']:.4f}(a={ema['ema_alpha']:.2f}) K.83={k83['arrc_r2']:.4f} "
                  f"pers={ema['persistence_r2']:.4f} ({time.time()-ct:.0f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
