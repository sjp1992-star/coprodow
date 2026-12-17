#!/usr/bin/env python3
"""
Phase B: sklearn models + Optuna hyperparameter tuning.
Must run in a separate process from PyTorch (sklearn/torch conflict on macOS ARM).

Usage:
    python _bench_sklearn.py --dataset dow --seed 42 --n-trials 20
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.linear_model import Ridge, ElasticNet, BayesianRidge
from sklearn.ensemble import (
    HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

SRC_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SRC_DIR.parent / "results" / "fair_benchmark"
NPZ_DIR = SRC_DIR.parent / "results" / "modern_benchmark"


def load_data(dataset):
    npz = np.load(NPZ_DIR / f"{dataset}_prepared.npz")
    if dataset == "dow":
        return dict(
            X_train=npz["X_train"].astype(np.float64),
            X_val=npz["X_val"].astype(np.float64),
            y_train=npz["y_train"].astype(np.float64),
            y_val=npz["y_val"].astype(np.float64),
            X_test=None, y_test=None,
        )
    else:
        return dict(
            X_train=npz["X_train"].astype(np.float64),
            X_val=npz["X_val"].astype(np.float64),
            X_test=npz["X_test"].astype(np.float64),
            y_train=npz["y_train"].astype(np.float64),
            y_val=npz["y_val"].astype(np.float64),
            y_test=npz["y_test"].astype(np.float64),
        )


# ── Model builders with Optuna search spaces ───────────────────

def build_ridge(trial, seed):
    alpha = trial.suggest_float("alpha", 0.01, 100.0, log=True)
    return Ridge(alpha=alpha)

def build_elasticnet(trial, seed):
    return ElasticNet(
        alpha=trial.suggest_float("alpha", 1e-4, 1.0, log=True),
        l1_ratio=trial.suggest_float("l1_ratio", 0.1, 0.9),
        max_iter=10000,
    )

def build_bayesianridge(trial, seed):
    return BayesianRidge(
        alpha_1=trial.suggest_float("alpha_1", 1e-7, 1e-4, log=True),
        alpha_2=trial.suggest_float("alpha_2", 1e-7, 1e-4, log=True),
    )

def build_histgbdt(trial, seed):
    return HistGradientBoostingRegressor(
        max_depth=trial.suggest_int("max_depth", 3, 8),
        learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
        max_iter=trial.suggest_int("max_iter", 100, 500),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 50),
        l2_regularization=trial.suggest_float("l2_reg", 1e-4, 10.0, log=True),
        random_state=seed,
    )

def build_xgboost(trial, seed):
    if not HAS_XGB:
        raise ImportError("xgboost not installed")
    return xgb.XGBRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 3, 8),
        learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        random_state=seed, n_jobs=1, verbosity=0,
    )

def build_lightgbm(trial, seed):
    if not HAS_LGB:
        raise ImportError("lightgbm not installed")
    return lgb.LGBMRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 3, 8),
        learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        random_state=seed, n_jobs=1, verbose=-1,
    )

def build_randomforest(trial, seed):
    return RandomForestRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 5, 15),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20),
        max_features=trial.suggest_float("max_features", 0.3, 1.0),
        random_state=seed, n_jobs=1,
    )

MODEL_BUILDERS = {
    "Ridge": build_ridge,
    "ElasticNet": build_elasticnet,
    "BayesianRidge": build_bayesianridge,
    "HistGBDT": build_histgbdt,
    "XGBoost": build_xgboost,
    "LightGBM": build_lightgbm,
    "RandomForest": build_randomforest,
}


def run_model(model_name, data, n_trials, seed):
    """Run Optuna tuning for one sklearn model."""
    builder = MODEL_BUILDERS[model_name]
    X_train, y_train = data["X_train"], data["y_train"]

    # Optuna objective: TimeSeriesSplit CV on training data
    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial):
        model = builder(trial, seed)
        scores = []
        for tr_idx, va_idx in tscv.split(X_train):
            model_clone = type(model)(**model.get_params())
            model_clone.fit(X_train[tr_idx], y_train[tr_idx])
            pred = model_clone.predict(X_train[va_idx])
            scores.append(r2_score(y_train[va_idx], pred))
        return -np.mean(scores)  # minimize negative R²

    study = optuna.create_study(direction="minimize",
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    tune_time = time.time() - t0

    # Retrain with best params on full training data
    best_params = study.best_trial.params
    best_model = builder(type("T", (), {
        "suggest_float": lambda s, n, *a, **kw: best_params[n],
        "suggest_int": lambda s, n, *a, **kw: best_params[n],
        "suggest_categorical": lambda s, n, *a, **kw: best_params[n],
    })(), seed)
    best_model.fit(X_train, y_train)

    # Evaluate
    val_r2 = r2_score(data["y_val"], best_model.predict(data["X_val"]))
    test_r2 = None
    if data["X_test"] is not None:
        test_r2 = r2_score(data["y_test"], best_model.predict(data["X_test"]))

    return {
        "model": model_name, "seed": seed,
        "val_r2": val_r2, "test_r2": test_r2,
        "n_params": 0, "epochs_trained": 0,
        "tune_time_s": tune_time,
        "best_params": json.dumps(best_params),
        "n_trials": n_trials,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["dow", "fcc"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    print(f"\n{'='*60}", flush=True)
    print(f" Sklearn Benchmark: {args.dataset.upper()}", flush=True)
    print(f" Seed={args.seed}, Trials={args.n_trials}", flush=True)
    print(f"{'='*60}\n", flush=True)

    data = load_data(args.dataset)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models = args.models or [k for k in MODEL_BUILDERS if k not in ("XGBoost",) or HAS_XGB]
    results = []

    for name in models:
        if name not in MODEL_BUILDERS:
            continue
        print(f"  {name} ({args.n_trials} trials)...", end="", flush=True)
        try:
            result = run_model(name, data, args.n_trials, args.seed)
            results.append(result)
            print(f" val R²={result['val_r2']:.4f}  "
                  f"test R²={result['test_r2']}  "
                  f"tune={result['tune_time_s']:.0f}s", flush=True)
        except Exception as e:
            print(f" FAILED: {e}", flush=True)

    import pandas as pd
    df = pd.DataFrame(results)
    out = RESULTS_DIR / f"sklearn_{args.dataset}_seed{args.seed}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}", flush=True)

    print(f"\n{'='*60}", flush=True)
    for r in sorted(results, key=lambda x: -(x.get("val_r2") or -999)):
        print(f"  {r['model']:15s}  val R²={r['val_r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
