#!/usr/bin/env python3
"""Run the Dow classical/hybrid panel (canonical cell: regular, L=1, D=1) on an arbitrary
reconstruction (event lists for train and val), with optional suspect-handling variants.

Mirrors src/run_sparse_lab_dow.py::run for that cell by calling the released functions
(make_base, oof_base_residuals, RecursiveResidualCorrector, sparse_lab) through
ext_common.evaluate (this folder), adding MAE and per-assay predictions.

usage:
  run_models.py --recon <recon.pkl> [--recon ...] --out <dir> [--bases ...] [--seeds ...]
                [--variant headline|retain|scored_not_fed|fed_not_scored]
                [--det-one-seed] [--max-minutes M]

Resumable: one CSV per output dir, a (recon, variant, base, seed) cell is skipped if present.
A recon.pkl is a dict(name=str, train=DataFrame[t,value,kind], val=DataFrame[t,value,kind],
meta=dict).  The special value --recon canonical uses the repository loader's events.

Reads the Dow files.  results.csv (RMSE and MAE in the units of the target) and preds/ (per-assay
predictions) hold Dow-derived values: keep them local.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, HERE)                                             # ext_common
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402
import ext_common as ec  # noqa: E402

import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402
from oof_residuals import oof_base_residuals  # noqa: E402
import run_sparse_lab_dow as runner  # noqa: E402

CLASSICAL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "RandomForest", "ExtraTrees",
             "XGBoost", "HistGBDT", "KSF-Net"]
DETERMINISTIC = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS", "HistGBDT"]   # seed std = 0 in canonical CSV
KEY = ["recon", "variant", "base_model", "seed"]


def canonical_recon(raw):
    ets = {}
    for name in ("train", "val"):
        r = raw[name]
        et = L.recover_with_pieces(r["t"], r["y"], r["float32"])
        ets[name] = et.df[["t", "value", "kind"]].copy()
    return dict(name="canonical", train=ets["train"], val=ets["val"], meta={})


def build_data(raw, rec, variant):
    keep_spikes = variant != "headline"
    trd, vad = L.frames_from_events(raw, rec["train"], rec["val"], remove_y_spikes=not keep_spikes)
    d = L.matrices_from_frames(trd, vad)
    # suspect positions in the scored validation series: the loader's own rule (value above
    # the maximum over ALL recovered training assays, not only the lag-complete ones)
    train_max = float(np.nanmax(trd[L.TARGET].to_numpy(dtype=float)))
    d["suspect"] = d["y_val"] > train_max
    d["train_max"] = train_max
    return d


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def evaluate_variant(yb_te, yte, correctors, prior, keys, variant, suspect):
    """Canonical evaluate (D=1, all assays returned) with the suspect handled per variant."""
    n = len(yte)
    mte = np.ones(n, bool)
    D = 1
    if variant == "scored_not_fed":
        mte = ~suspect                       # suspect never returns to corrector / persistence
    rows, preds, eval_mask = ec.evaluate(sl, yb_te, yte, mte, D, correctors, prior, keys)
    if variant == "fed_not_scored":
        eval_mask = eval_mask & ~suspect
    # recompute every metric on the variant's eval mask (identical to ec rows when unchanged)
    yt = yte[eval_mask]
    pers = preds["persistence"].astype(float)
    out = []
    for rrow in rows:
        mode = rrow["mode"]
        if mode in preds:
            p = preds[mode].astype(float)
        else:
            with np.errstate(all="ignore"):
                p = sl.sparse_arrc(yb_te, yte, mte, D, correctors[mode])
        m = sl._metrics(yt, p[eval_mask])
        mp = sl._metrics(yt, pers[eval_mask])
        mb = sl._metrics(yt, yb_te[eval_mask])
        mse = lambda q: float(np.mean((yt - q[eval_mask]) ** 2))  # noqa: E731
        rrow.update({
            "n_eval": int(eval_mask.sum()),
            "base_test_r2": round(mb["r2"], 6), "persistence_r2": round(mp["r2"], 6),
            "arrc_r2": round(m["r2"], 6), "arrc_rmse": round(m["rmse"], 6),
            "persistence_rmse": round(mp["rmse"], 6),
            "skill_vs_pers": round(1.0 - mse(p) / mse(pers), 6),
            "base_skill_vs_pers": round(1.0 - mse(yb_te) / mse(pers), 6),
            "arrc_mae": round(mae(yt, p[eval_mask]), 6),
            "persistence_mae": round(mae(yt, pers[eval_mask]), 6),
            "base_mae": round(mae(yt, yb_te[eval_mask]), 6),
            "variant": variant,
        })
        out.append(rrow)
    return out, preds, eval_mask, mte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", nargs="+", default=CLASSICAL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--variant", nargs="+", default=["headline"])
    ap.add_argument("--det-one-seed", action="store_true",
                    help="run seed-invariant bases with the first seed only")
    ap.add_argument("--max-minutes", type=float, default=110.0)
    ap.add_argument("--save-preds", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, "results.csv")
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(map(tuple, prev[KEY].drop_duplicates().astype(str).values.tolist()))
    header = os.path.exists(out_csv)
    raw = L.load_raw()
    t_start = time.time()
    for rspec in a.recon:
        rec = canonical_recon(raw) if rspec == "canonical" else pickle.load(open(rspec, "rb"))
        rname = rec["name"]
        for variant in a.variant:
            data = None
            for seed_i, seed in enumerate(a.seeds):
                for base in a.bases:
                    if a.det_one_seed and base in DETERMINISTIC and seed_i > 0:
                        continue
                    key = (rname, variant, base, str(seed))
                    if key in done:
                        continue
                    if (time.time() - t_start) / 60.0 > a.max_minutes:
                        print(f"[stop] time budget reached; rerun to resume", flush=True)
                        return
                    if data is None:
                        data = build_data(raw, rec, variant)
                        print(f"[data] {rname}/{variant}: train={len(data['y_train'])} val={len(data['y_val'])} "
                              f"suspects_scored={int(data['suspect'].sum())}", flush=True)
                    Xtr, Xte, ytr, yte, kiv = data["X_train"], data["X_val"], data["y_train"], data["y_val"], data["kiv_indices"]
                    ct = time.time()
                    try:
                        with np.errstate(all="ignore"):
                            model = runner.make_base(base, seed, kiv)
                            model.fit(Xtr, ytr)
                            yb_te = np.asarray(model.predict(Xte), dtype=float)

                            def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv):
                                m = runner.make_base(_b, _s, _k)
                                m.fit(X_tr, y_tr)
                                return m.predict(X_te)
                            y_oof, yb_oof = oof_base_residuals(_fp, Xtr, ytr, n_splits=5)
                    except Exception as e:  # noqa: BLE001
                        print(f"[FAIL] {key}: {type(e).__name__}: {e}", flush=True)
                        continue
                    prior = float(ytr[-1])
                    correctors = ec.fit_correctors(RecursiveResidualCorrector, y_oof, yb_oof)
                    keys = {"recon": rname, "base_model": base, "seed": seed,
                            "n_train_labels": int(len(ytr)), "n_val_assays": int(len(yte))}
                    rows, preds, ev, mte = evaluate_variant(yb_te, yte, correctors, prior, keys,
                                                            variant, data["suspect"])
                    pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not header, index=False)
                    header = True
                    done.add(key)
                    if a.save_preds:
                        pdir = os.path.join(a.out, "preds")
                        os.makedirs(pdir, exist_ok=True)
                        np.savez_compressed(os.path.join(pdir, f"{rname}__{variant}__{base}__{seed}.npz"),
                                            y=yte.astype(np.float64), t=data["t_val"], eval_mask=ev, mte=mte,
                                            **{k: v for k, v in preds.items()})
                    ema = [r for r in rows if r["mode"] == "ema_adaptive"][0]
                    print(f"[ok] {rname}/{variant}/{base}/s{seed} static={ema['base_test_r2']:.4f} "
                          f"emaA={ema['arrc_r2']:.4f} pers={ema['persistence_r2']:.4f} "
                          f"skill={ema['skill_vs_pers']:.3f} mae={ema['arrc_mae']:.4f} ({time.time()-ct:.1f}s)",
                          flush=True)
    print(f"[done] {time.time()-t_start:.0f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
