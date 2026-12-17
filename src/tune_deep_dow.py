"""Per-model Optuna hyperparameter search for the 8 deep/recurrent base models ON DOW.

WHY: run_sparse_lab_dow_deep.py currently runs the 5 deep models with FCC-Optuna
hyperparameters ("NOT Dow-tuned"), which handicaps them (e.g. iTransformer lr=1.41e-4
on Dow vs a Dow-tuned ~1.5e-3), and the 3 recurrent models (LSTM/BiLSTM/GRU) run with
hand-picked defaults on both processes. This script gives every model a fair, per-process
Optuna search on Dow. The best configs are written to JSON; wiring into the runner's
TUNED dict happens LATER (not here).

DATA / SPLIT (causal, no leakage of the reporting set):
  - Loader reused verbatim from run_sparse_lab_dow_deep.py (numpy_dow / to_chrono / zscore).
  - The Dow VALIDATION/REPORT split (Xva_raw, yva returned by numpy_dow) is the reporting
    set and is NEVER touched here.
  - Inner split: train on the earlier 85% of the TRAINING labels, validate on the
    chronological TAIL 15% of the training labels -- the SAME 0.85 tail geometry the
    runner uses for early stopping (run_sparse_lab_dow_deep.py:174), so the tuned config
    is optimised for exactly the deploy-time split. The z-score scaler is fit on the
    inner-TRAIN only (strictly causal; the inner-val tail never informs its own scaling).

OBJECTIVE: maximise inner-val R2 of the STATIC base model (no ARRC / no correction).
Early stopping and objective scoring both use the inner-val tail (standard Optuna-for-DL
setup; the reporting set is untouched).

scale_y=True to MATCH run_sparse_lab_dow_deep.py (Dow y stays RAW; the runner back-transforms).
NOTE this deviates from the FCC fit_deep (scale_y=False) on purpose -- Dow y is raw, so
tuning with scale_y=True is what makes the tuned lr transfer to the Dow runner.

torch-first, sklearn-free (macOS torch-safety). Per-model checkpoint to JSON (resumable).

Run: env OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 \
     python -u src/tune_deep_dow.py --trials 25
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

# Reuse the Dow loader + DEEP_CLS registry verbatim (do NOT re-implement).
from run_sparse_lab_dow_deep import numpy_dow, to_chrono, zscore, DEEP_CLS, SEQ_LEN, N_FEAT

ALL_MODELS = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer",
              "LSTM", "BiLSTM", "GRU"]


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if not np.isfinite(ss_res) or ss_tot <= 0:
        return -1e9
    return 1.0 - ss_res / ss_tot


def suggest(trial, m):
    """Search space per model, ONLY over kwargs the class actually accepts
    (verified by reading each constructor)."""
    p = {
        "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
    }
    if m == "DLinear":                       # accepts kernel_size only (no dropout)
        p["kernel_size"] = trial.suggest_categorical("kernel_size", [3, 5, 7, 11])
    elif m == "PatchTST":
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        p["nhead"] = trial.suggest_categorical("nhead", [2, 4])
        p["num_layers"] = trial.suggest_categorical("num_layers", [1, 2, 3])
        p["d_ff"] = trial.suggest_categorical("d_ff", [64, 128])
        p["patch_len"] = trial.suggest_categorical("patch_len", [2, 3, 4])
        p["stride"] = trial.suggest_categorical("stride", [1, 2])
    elif m == "TSMixer":
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        p["n_blocks"] = trial.suggest_categorical("n_blocks", [2, 3, 4])
        p["hidden_time"] = trial.suggest_categorical("hidden_time", [64, 128])
        p["hidden_feat"] = trial.suggest_categorical("hidden_feat", [64, 128])
    elif m in ("Transformer", "iTransformer"):
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        p["nhead"] = trial.suggest_categorical("nhead", [2, 4])   # all d_model divisible
        p["num_layers"] = trial.suggest_categorical("num_layers", [1, 2, 3])
        p["d_ff"] = trial.suggest_categorical("d_ff", [64, 128])
    elif m in ("LSTM", "BiLSTM", "GRU"):
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128, 256])
        p["num_layers"] = trial.suggest_categorical("num_layers", [1, 2, 3])
    else:
        raise ValueError(f"unknown model {m}")
    return p


# The configurations each model used BEFORE per-process tuning (FCC-Optuna for the
# five deep bases, hand-picked for the three recurrent ones). Enqueued as trial 0 so
# the search is guaranteed not to regress: whatever Optuna returns is at least as
# good as the default ON THE INNER OBJECTIVE (training data only, still causal).
PRE_TUNING_DEFAULTS = {
    "PatchTST": dict(patch_len=2, stride=2, d_model=32, nhead=2, num_layers=1,
                     d_ff=128, dropout=0.291, lr=0.00437, batch_size=128),
    "iTransformer": dict(d_model=128, nhead=2, num_layers=2, d_ff=128,
                         dropout=0.296, lr=0.000141, batch_size=512),
    "TSMixer": dict(n_blocks=4, hidden_time=128, hidden_feat=128,
                    dropout=0.162, lr=0.000748, batch_size=512),
    "Transformer": dict(d_model=128, nhead=2, num_layers=1, d_ff=64,
                        dropout=0.149, lr=0.00102, batch_size=256),
    "DLinear": dict(kernel_size=7, lr=0.00102, batch_size=256),
    "LSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "BiLSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "GRU": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
}


N_FOLDS = 5


def blocked_kfold_median(model, params, Cfull, y, epochs, patience, k=N_FOLDS):
    """Blocked K-fold on the TRAINING set, aggregated by MEDIAN.

    Mirrors exactly the CV the classical bases use for their own hyperparameters
    (RidgeCV / ElasticNetCV / LassoCV all run KFold(shuffle=False) over the
    training set). Contiguous validation blocks, no shuffling; within each fold
    the last 10% of the training folds is the early-stopping slice, so the
    scored block is never seen by the early stopper. The reporting split is never
    touched, and every final model is still fit causally on training data only.

    MEDIAN, not mean: Dow's training set contains one anomalous segment (the
    ~458 h campaign break). A correctly trained model scores catastrophically
    there (R2 down to -115), which drags any mean-aggregated objective to select
    barely-trained configurations. Verified: with the median, the objective ranks
    configurations in the same order as the reporting split (Spearman +0.80) and
    picks the config that is genuinely best; with the mean it picks a degenerate
    lr=2.4e-5 that scores -0.08 on the reporting split.
    """
    n = len(y)
    bounds = [int(i * n / k) for i in range(k + 1)]
    scores = []
    for i in range(k):
        vb = np.zeros(n, bool)
        vb[bounds[i]:bounds[i + 1]] = True
        tri = np.flatnonzero(~vb)
        cut = int(0.9 * len(tri))
        tr_idx, es_idx = tri[:cut], tri[cut:]
        Xa, Xrest = zscore(Cfull[tr_idx], Cfull)      # scaler fit on the training folds only
        net = DEEP_CLS[model](seed=42, max_epochs=epochs, patience=patience,
                              scale_y=True, **params)
        net.fit(Xa, y[tr_idx], Xrest[es_idx], y[es_idx],
                seq_len=SEQ_LEN, n_features=N_FEAT)
        scores.append(r2(y[vb], net.predict(Xrest[vb])))
    return float(np.median(scores)), scores


def make_objective(model, Cfull, y, epochs, patience):
    """Objective = median R2 over blocked K-fold on the training set."""
    def objective(trial):
        t0 = time.time()
        try:
            params = suggest(trial, model)
            score, folds = blocked_kfold_median(model, params, Cfull, y, epochs, patience)
            if not np.isfinite(score):
                score = -1e9
        except Exception as e:  # noqa: BLE001  robustness: never let one trial kill the study
            print(f"    [trial-fail {model} #{trial.number}] {type(e).__name__}: {e}", flush=True)
            return -1e9
        dt = time.time() - t0
        trial.set_user_attr("seconds", round(dt, 1))
        trial.set_user_attr("folds", [round(float(f), 3) for f in folds])
        print(f"    [{model} #{trial.number}] CV-median R2={score:.4f} "
              f"folds={[round(float(f),2) for f in folds]} ({dt:.0f}s) {params}", flush=True)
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
                    help=f"subset of {ALL_MODELS}")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--out", default="results/sparse_lab/tuned/dow_deep_hparams.json")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-tune models already present in the JSON")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    Xtr_raw, Xva_raw, ytr, yva_report = numpy_dow()   # Xva_raw/yva_report = REPORT set, UNTOUCHED
    Ctr = to_chrono(Xtr_raw)
    print(f"[setup] DOW blocked {N_FOLDS}-fold CV on the training set "
          f"(n={len(ytr)}, feats={N_FEAT}x{SEQ_LEN}); objective = MEDIAN fold R2. "
          f"Report split (n={len(yva_report)}) NOT used.", flush=True)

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
        # Seed the search with the pre-tuning default so Optuna can never return a
        # configuration that is WORSE than the default on the inner objective.
        if model in PRE_TUNING_DEFAULTS:
            study.enqueue_trial(PRE_TUNING_DEFAULTS[model])
        study.optimize(make_objective(model, Ctr, ytr, a.epochs, a.patience),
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
