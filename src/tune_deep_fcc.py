"""Per-model Optuna hyperparameter search for the 3 RECURRENT base models ON FCC.

WHY: the 5 deep models (DLinear/PatchTST/TSMixer/Transformer/iTransformer) already have
FCC-Optuna configs baked into run_sparse_lab_deep.py's TUNED dict -- LEAVE THOSE ALONE.
Only the recurrent models (LSTM/BiLSTM/GRU, added 2026-07-09) run on FCC with hand-picked
defaults, so this script gives just those three a fair FCC Optuna search. Best configs go
to JSON; wiring into the runner happens LATER (not here).

DATA / SPLIT (causal): load_fcc_numpy() is reused verbatim and returns an 80/10/10
chronological split (Xtr/Xva/Xte). The inner split for tuning is the existing (Xva, yva)
validation split -- that IS the proper held-out val fit_deep uses for early stopping, so it
is fair and causal. The TEST split (Xte, yte) is the reporting set and is NEVER touched here.

OBJECTIVE: maximise inner-val (Xva) R2 of the STATIC base model (no ARRC / no correction).
Early stopping and objective scoring both use (Xva, yva).

scale_y=False to MATCH fit_deep (FCC y is already z-scored by load_fcc_numpy), seq_len=10,
n_features=15.

torch-first, sklearn-free (macOS torch-safety). Per-model checkpoint to JSON (resumable).

NOTE: an older, unrelated dense lr x weight-decay ceiling grid for the 5 deep models that
previously lived at this path was preserved as src/tune_deep_fcc_dense_ceiling.py.

Run: env OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 \
     python -u src/tune_deep_fcc.py --trials 25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch  # noqa: F401  import torch BEFORE anything sklearn-adjacent (macOS safety)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import optuna  # optuna core does not import sklearn

# Reuse the FCC loader + DEEP_CLS registry verbatim (do NOT re-implement).
from run_sparse_lab_deep import load_fcc_numpy, DEEP_CLS

SEQ_LEN = 10
N_FEAT = 15
# Only the recurrent models: the 5 deep models keep their existing FCC-Optuna TUNED configs.
ALL_MODELS = ["LSTM", "BiLSTM", "GRU"]


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if not np.isfinite(ss_res) or ss_tot <= 0:
        return -1e9
    return 1.0 - ss_res / ss_tot


def suggest(trial, m):
    """Search space for the recurrent models, ONLY over accepted kwargs
    (verified against modern_models/lstm.py: hidden / num_layers / dropout + base lr/batch_size)."""
    if m not in ("LSTM", "BiLSTM", "GRU"):
        raise ValueError(f"tune_deep_fcc only tunes recurrent models, got {m}")
    return {
        "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "hidden": trial.suggest_categorical("hidden", [32, 64, 128, 256]),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
    }


def make_objective(model, Xtr, ytr, Xva, yva, epochs, patience):
    def objective(trial):
        t0 = time.time()
        try:
            params = suggest(trial, model)
            net = DEEP_CLS[model](seed=42, max_epochs=epochs, patience=patience,
                                  scale_y=False, **params)         # FCC y already z-scored
            net.fit(Xtr, ytr, Xva, yva, seq_len=SEQ_LEN, n_features=N_FEAT)
            score = r2(yva, net.predict(Xva))
            if not np.isfinite(score):
                score = -1e9
        except Exception as e:  # noqa: BLE001  robustness: never let one trial kill the study
            print(f"    [trial-fail {model} #{trial.number}] {type(e).__name__}: {e}", flush=True)
            return -1e9
        dt = time.time() - t0
        trial.set_user_attr("seconds", round(dt, 1))
        print(f"    [{model} #{trial.number}] inner-val R2={score:.4f} ({dt:.0f}s) {params}",
              flush=True)
        return score
    return objective


def load_ckpt(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_ckpt(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS,
                    help=f"subset of {ALL_MODELS} (recurrent only)")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--out", default="results/sparse_lab/tuned/fcc_deep_hparams.json")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-tune models already present in the JSON")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    Xtr, Xva, Xte, ytr, yva, yte = load_fcc_numpy()   # Xte/yte = TEST reporting set, UNTOUCHED
    print(f"[setup] FCC inner-tune train={len(ytr)} inner-val={len(yva)} "
          f"feats={N_FEAT}x{SEQ_LEN}  (test n={len(yte)} NOT used)", flush=True)

    results = load_ckpt(a.out)
    t_all = time.time()
    for model in a.models:
        if model in results and not a.overwrite:
            print(f"[skip] {model} already in {a.out} "
                  f"(R2={results[model].get('best_inner_val_r2')})", flush=True)
            continue
        print(f"[study] {model}: {a.trials} trials", flush=True)
        t0 = time.time()
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(make_objective(model, Xtr, ytr, Xva, yva, a.epochs, a.patience),
                       n_trials=a.trials, gc_after_trial=True)
        secs = [t.user_attrs.get("seconds") for t in study.trials
                if t.user_attrs.get("seconds") is not None]
        results[model] = {
            "best_inner_val_r2": round(float(study.best_value), 5),
            "params": study.best_params,
            "n_trials": len(study.trials),
            "median_seconds_per_trial": round(float(np.median(secs)), 1) if secs else None,
            "study_seconds": round(time.time() - t0, 1),
        }
        save_ckpt(a.out, results)                     # per-model checkpoint
        print(f"[done] {model} best inner-val R2={results[model]['best_inner_val_r2']} "
              f"({results[model]['study_seconds']}s) -> {a.out}", flush=True)

    print(f"\n===== SUMMARY ({time.time()-t_all:.0f}s total) =====", flush=True)
    for model in a.models:
        if model in results:
            r = results[model]
            print(f"  {model:14s} R2={r['best_inner_val_r2']:.4f}  "
                  f"~{r.get('median_seconds_per_trial')}s/trial  {r['params']}", flush=True)


if __name__ == "__main__":
    main()
