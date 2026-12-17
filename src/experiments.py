"""Baseline configurations, hyperparameter tuning, and experiment runners.

Houses the wide-suite baseline tuning grids, the TimeSeriesSplit
hyperparameter search wrapper, and the two end-to-end experiment
drivers used by `python3 src/ksf_net.py --dataset {dow,fcc,both}`.

Extracted from `ksf_net.py` on the `publish-cep-2026` branch
(2026-05-02). Public symbols are re-exported back into `ksf_net` so
the existing CLI entry point and the 30+ runner scripts continue to
import via `from ksf_net import run_experiment_dow, ...`.

The `main()` CLI parser stays in `ksf_net.py` (see test_ksf_cli_args.py
for why: monkeypatching `ksf_net.run_experiment_dow` must affect
the CLI dispatch).

Public API:
  Constants:
    HEAVY_BASELINES, QUICK_BASELINE_KEEP, STANDARD_BASELINE_KEEP
  Functions:
    get_baseline_configs
    _truncate_param_grid
    prepare_baseline_configs
    resolve_n_random
    tune_model_cv
    _save_results_checkpoint
    run_experiment_dow
    run_experiment_fcc
"""
from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Optional baselines
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from data_loaders import (
    DOW_KIVS,
    FCC_KIVS,
    RESULTS_DIR,
    SAFE_N_JOBS,
    SEED,
    _filter_windowed_kiv_indices,
    load_dow_data,
    load_fcc_data,
    prepare_dow_features,
    resolve_kiv_indices,
)
# KSFNet is imported lazily inside run_experiment_dow / run_experiment_fcc
# to avoid the circular import that triggers when ksf_net.py is run as the
# CLI entry point (`python3 src/ksf_net.py ...`). Under pytest the import
# graph is `tests -> ksf_net -> experiments -> ksf_net (cached)` and works
# fine, but under the CLI ksf_net loads as `__main__`, which forces a
# second copy of ksf_net to be reimported by experiments and breaks at
# the `from experiments import HEAVY_BASELINES` line in ksf_net.


# =============================================================================
# Baseline Models (with proper hyperparameter tuning)
# =============================================================================
def get_baseline_configs() -> Dict[str, Dict]:
    """Return baseline models with tuning grids for TimeSeriesSplit CV."""
    baselines = {
        # Linear models
        "OLS": {
            "model": LinearRegression(),
            "params": {},
        },
        "Ridge": {
            "model": Ridge(),
            "params": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        },
        "Lasso": {
            "model": Lasso(max_iter=5000),
            "params": {"alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]},
        },
        "ElasticNet": {
            "model": ElasticNet(max_iter=5000),
            "params": {
                "alpha": [0.0001, 0.001, 0.01, 0.1],
                "l1_ratio": [0.1, 0.5, 0.9],
            },
        },
        "BayesianRidge": {
            "model": BayesianRidge(),
            "params": {},
        },
        "Huber": {
            "model": HuberRegressor(max_iter=500),
            "params": {"epsilon": [1.1, 1.35, 1.5, 2.0]},
        },
        # Tree-based (with regularization to prevent overfitting)
        "HistGBDT": {
            "model": HistGradientBoostingRegressor(random_state=SEED),
            "params": {
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_iter": [200, 500],
                "min_samples_leaf": [10, 20, 50],
                "l2_regularization": [0.1, 1.0, 10.0],
            },
        },
        "RandomForest": {
            "model": RandomForestRegressor(random_state=SEED, n_jobs=SAFE_N_JOBS),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [6, 10, 15],
                "min_samples_leaf": [5, 10, 20],
                "max_features": [0.5, 0.7, 1.0],
            },
        },
        "ExtraTrees": {
            "model": ExtraTreesRegressor(random_state=SEED, n_jobs=SAFE_N_JOBS),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [6, 10, 15],
                "min_samples_leaf": [5, 10, 20],
            },
        },
        "AdaBoost": {
            "model": AdaBoostRegressor(random_state=SEED),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.1, 0.5],
            },
        },
        "GradientBoosting": {
            "model": GradientBoostingRegressor(random_state=SEED),
            "params": {
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "n_estimators": [100, 200],
                "min_samples_leaf": [10, 20],
                "subsample": [0.7, 0.9],
            },
        },
    }

    if HAS_XGB:
        baselines["XGBoost"] = {
            "model": xgb.XGBRegressor(random_state=SEED, verbosity=0, n_jobs=SAFE_N_JOBS),
            "params": {
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "n_estimators": [200, 500],
                "min_child_weight": [5, 10, 20],
                "subsample": [0.7, 0.9],
                "colsample_bytree": [0.5, 0.7, 1.0],
                "reg_lambda": [1.0, 5.0, 10.0],
            },
        }

    if HAS_LGB:
        baselines["LightGBM"] = {
            "model": lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=SAFE_N_JOBS),
            "params": {
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "n_estimators": [200, 500],
                "min_child_samples": [10, 20, 50],
                "reg_lambda": [1.0, 5.0, 10.0],
                "subsample": [0.7, 0.9],
            },
        }

    return baselines


HEAVY_BASELINES = {"RandomForest", "ExtraTrees", "XGBoost", "LightGBM"}
QUICK_BASELINE_KEEP = {
    "OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "Huber",
    "HistGBDT", "GradientBoosting",
}
STANDARD_BASELINE_KEEP = {
    "OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "Huber",
    "HistGBDT", "GradientBoosting", "AdaBoost", "RandomForest", "ExtraTrees",
    "XGBoost", "LightGBM",
}


def _truncate_param_grid(param_grid: Dict, max_values: int) -> Dict:
    """Reduce each parameter candidate list to keep tuning bounded."""
    if not param_grid:
        return {}
    out = {}
    for k, v in param_grid.items():
        if isinstance(v, list):
            out[k] = v[:max_values]
        else:
            out[k] = v
    return out


def prepare_baseline_configs(
    quick_mode: bool = False,
    include_heavy_baselines: bool = False,
) -> Dict[str, Dict]:
    """Build a bounded baseline suite to avoid long apparent hangs."""
    cfgs = copy.deepcopy(get_baseline_configs())
    keep = QUICK_BASELINE_KEEP if quick_mode else STANDARD_BASELINE_KEEP
    max_values = 2 if quick_mode else 3

    cfgs = {k: v for k, v in cfgs.items() if k in keep}
    if not include_heavy_baselines:
        cfgs = {k: v for k, v in cfgs.items() if k not in HEAVY_BASELINES}

    for name in cfgs:
        cfgs[name]["params"] = _truncate_param_grid(cfgs[name].get("params", {}), max_values=max_values)
    return cfgs


def resolve_n_random(
    quick_mode: bool,
    include_heavy_baselines: bool,
    n_random_override: Optional[int],
) -> int:
    """Pick RandomizedSearch iterations with safe defaults."""
    if n_random_override is not None:
        return max(1, int(n_random_override))
    if quick_mode:
        return 3
    return 6 if include_heavy_baselines else 8


def tune_model_cv(
    model,
    param_grid: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 3,
    n_random: int = 30,
) -> Tuple[BaseEstimator, Dict, float]:
    """Tune model with randomized search on TimeSeriesSplit.

    Returns:
        (best_model, best_params, best_cv_score)
    """
    from sklearn.model_selection import RandomizedSearchCV

    if not param_grid:
        # No tuning needed
        model.fit(X_train, y_train)
        return model, {}, np.nan

    tscv = TimeSeriesSplit(n_splits=n_splits)

    # Calculate total combinations
    total_combos = 1
    for v in param_grid.values():
        total_combos *= len(v)

    n_iter = min(n_random, total_combos)

    search = RandomizedSearchCV(
        model,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=tscv,
        scoring="r2",
        random_state=SEED,
        n_jobs=SAFE_N_JOBS,
        error_score=-999,
    )
    search.fit(X_train, y_train)

    return search.best_estimator_, search.best_params_, search.best_score_


def _save_results_checkpoint(results: Dict, out_path: Path) -> None:
    """Persist intermediate results to avoid losing progress on interruption."""
    os.makedirs(out_path.parent, exist_ok=True)
    df = pd.DataFrame(results).T
    df.index.name = "model"
    df.to_csv(out_path)


# =============================================================================
# Experiment Runner
# =============================================================================
def run_experiment_dow(
    n_lags: int = 5,
    run_baselines: bool = True,
    quick_mode: bool = False,
    include_heavy_baselines: bool = False,
    n_random_override: Optional[int] = None,
    selector_mode: str = "hard_union",
    max_extra_ratio: float = 0.15,
    min_kiv_keep: int = 0,
    kiv_soft_quantile: float = 0.85,
    fusion_mode: str = "alpha",
    fusion_oof_splits: int = 3,
) -> Dict:
    """Run full KSF-Net experiment on Dow dataset."""
    from ksf_net import KSFNet  # lazy: see import-section comment

    print("=" * 70)
    print("EXPERIMENT: Dow Impurity Prediction")
    print("=" * 70)

    # Load data
    print("\n[1/5] Loading Dow data...")
    train_df, val_df = load_dow_data(use_outlier_removed=True)
    X_train, X_val, y_train, y_val, feat_names = prepare_dow_features(
        train_df, val_df, n_lags=n_lags
    )
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}")
    print(f"  Features: {len(feat_names)} (base 44 + {n_lags} lags)")

    # Resolve KIV indices
    kiv_idx = resolve_kiv_indices(DOW_KIVS, feat_names)
    print(f"  KIV indices: {len(kiv_idx)} variables")

    results = {}
    out_path = RESULTS_DIR / "ksf_dow_results.csv"

    # --- KSF-Net (full) ---
    print("\n[2/5] Training KSF-Net (full pipeline)...")
    t0 = time.time()
    ksf = KSFNet(
        kiv_indices=kiv_idx,
        n_slow=8, n_fast=8,
        stability_threshold=0.5,
        selector_mode=selector_mode,
        max_extra_ratio=max_extra_ratio,
        min_kiv_keep=min_kiv_keep,
        kiv_soft_quantile=kiv_soft_quantile,
        fast_model_type="histgbdt",
        use_selection=True, use_sfa=True, use_dual=True,
        fusion_mode=fusion_mode,
        fusion_oof_splits=fusion_oof_splits,
        ridge_alpha=1.0,
        histgbdt_max_depth=4, histgbdt_lr=0.05,
        histgbdt_max_iter=300, histgbdt_min_samples_leaf=20,
        histgbdt_l2=1.0,
        histgbdt_loss="absolute_error",
    )
    ksf.fit(X_train, y_train, X_val, y_val)
    metrics = ksf.evaluate(X_val, y_val)
    elapsed = time.time() - t0

    n_selected = len(ksf.selector_.selected_indices_) if ksf.selector_ else X_train.shape[1]
    alpha_val = ksf.regressor_.alpha_ if ksf.use_dual else None

    results["KSF-Net"] = {**metrics, "time": elapsed, "n_features": n_selected, "alpha": alpha_val}
    print(f"  R2={metrics['r2']:.4f}  RMSE={metrics['rmse']:.4f}  NRMSE={metrics['nrmse']:.4f}")
    print(f"  Selected {n_selected}/{len(feat_names)} features, fusion α={alpha_val}")
    print(f"  Time: {elapsed:.1f}s")
    _save_results_checkpoint(results, out_path)

    # --- Ablation variants ---
    print("\n[3/5] Running ablation variants...")
    ablation_configs = {
        "KSF-Net (no selection)": dict(use_selection=False, use_sfa=True, use_dual=True),
        "KSF-Net (no SFA)": dict(use_selection=True, use_sfa=False, use_dual=True),
        "KSF-Net (no dual)": dict(use_selection=True, use_sfa=True, use_dual=False),
        "KSF-Net (selection only)": dict(use_selection=True, use_sfa=False, use_dual=False),
    }

    for name, cfg in ablation_configs.items():
        t0 = time.time()
        model = KSFNet(
            kiv_indices=kiv_idx,
            n_slow=8, n_fast=8,
            stability_threshold=0.5,
            selector_mode=selector_mode,
            max_extra_ratio=max_extra_ratio,
            min_kiv_keep=min_kiv_keep,
            kiv_soft_quantile=kiv_soft_quantile,
            fast_model_type="histgbdt",
            fusion_mode=fusion_mode,
            fusion_oof_splits=fusion_oof_splits,
            ridge_alpha=1.0,
            histgbdt_max_depth=4, histgbdt_lr=0.05,
            histgbdt_max_iter=300, histgbdt_min_samples_leaf=20,
            histgbdt_l2=1.0,
            histgbdt_loss="absolute_error",
            **cfg,
        )
        model.fit(X_train, y_train, X_val, y_val)
        m = model.evaluate(X_val, y_val)
        elapsed = time.time() - t0
        results[name] = {**m, "time": elapsed}
        print(f"  {name}: R2={m['r2']:.4f}  RMSE={m['rmse']:.4f}  ({elapsed:.1f}s)")
        _save_results_checkpoint(results, out_path)

    # --- Baselines ---
    if run_baselines:
        print("\n[4/5] Training tuned baselines...")
        # Scale for linear models
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_val_sc = scaler.transform(X_val)

        baseline_cfgs = prepare_baseline_configs(
            quick_mode=quick_mode,
            include_heavy_baselines=include_heavy_baselines,
        )
        n_random = resolve_n_random(
            quick_mode=quick_mode,
            include_heavy_baselines=include_heavy_baselines,
            n_random_override=n_random_override,
        )

        mode = "quick" if quick_mode else "standard"
        print(f"  Baseline mode={mode}, heavy={include_heavy_baselines}, n_random={n_random}")
        print(f"  Models: {', '.join(baseline_cfgs.keys())}")

        for name, cfg in baseline_cfgs.items():
            try:
                t0 = time.time()
                # Use scaled data for linear models, raw for tree-based
                is_linear = name in ["OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "Huber"]
                X_tr = X_train_sc if is_linear else X_train
                X_va = X_val_sc if is_linear else X_val

                print(f"  -> {name}: tuning and fitting...")

                best_model, best_params, cv_score = tune_model_cv(
                    cfg["model"], cfg["params"], X_tr, y_train,
                    n_splits=3, n_random=n_random,
                )

                y_pred = best_model.predict(X_va)
                m = {
                    "r2": r2_score(y_val, y_pred),
                    "rmse": np.sqrt(mean_squared_error(y_val, y_pred)),
                    "nrmse": np.sqrt(mean_squared_error(y_val, y_pred)) / np.std(y_val),
                }
                elapsed = time.time() - t0
                results[name] = {**m, "time": elapsed, "best_params": str(best_params), "cv_r2": cv_score}
                print(f"  {name}: R2={m['r2']:.4f}  RMSE={m['rmse']:.4f}  CV-R2={cv_score:.4f}  ({elapsed:.1f}s)")
                _save_results_checkpoint(results, out_path)
            except Exception as e:
                print(f"  {name}: FAILED - {e}")
                results[name] = {"r2": np.nan, "rmse": np.nan, "nrmse": np.nan, "error": str(e)}
                _save_results_checkpoint(results, out_path)

    # --- Save results ---
    print("\n[5/5] Saving results...")
    results_df = pd.DataFrame(results).T
    results_df.index.name = "model"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df.to_csv(out_path)
    print(f"  Saved to {out_path}")

    # Save selection summary
    if ksf.selector_ is not None:
        sel_df = ksf.selector_.get_selection_summary(feat_names)
        sel_path = RESULTS_DIR / "ksf_dow_selection.csv"
        sel_df.to_csv(sel_path, index=False)
        print(f"  Selection summary saved to {sel_path}")

    return results


def run_experiment_fcc(
    window_size: int = 10,
    kiv_recent_steps: int = 3,
    run_baselines: bool = True,
    quick_mode: bool = False,
    include_heavy_baselines: bool = False,
    n_random_override: Optional[int] = None,
    selector_mode: str = "hard_union",
    max_extra_ratio: float = 0.15,
    min_kiv_keep: int = 0,
    kiv_soft_quantile: float = 0.85,
    fusion_mode: str = "alpha",
    fusion_oof_splits: int = 3,
) -> Dict:
    """Run full KSF-Net experiment on FCC dataset."""
    from ksf_net import KSFNet  # lazy: see import-section comment

    print("=" * 70)
    print("EXPERIMENT: FCC Co-processing Benchmark")
    print("=" * 70)

    # Load data
    print("\n[1/5] Loading FCC data...")
    X_train, X_val, X_test, y_train, y_val, y_test, feat_names = load_fcc_data(
        window_size=window_size
    )
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Resolve KIV indices for windowed features
    kiv_idx_all = resolve_kiv_indices(FCC_KIVS, feat_names)
    kiv_idx = _filter_windowed_kiv_indices(
        kiv_idx_all,
        feat_names,
        keep_recent_steps=kiv_recent_steps,
    )
    print(f"  KIV indices (all windows): {len(kiv_idx_all)}")
    print(f"  KIV indices (recent {kiv_recent_steps} steps): {len(kiv_idx)}")

    results = {}
    out_path = RESULTS_DIR / "ksf_fcc_results.csv"

    # --- KSF-Net (full) ---
    print("\n[2/5] Training KSF-Net (full pipeline)...")
    t0 = time.time()
    ksf = KSFNet(
        kiv_indices=kiv_idx,
        n_slow=10, n_fast=10,
        stability_threshold=0.4,
        selector_mode=selector_mode,
        max_extra_ratio=max_extra_ratio,
        min_kiv_keep=min_kiv_keep,
        kiv_soft_quantile=kiv_soft_quantile,
        fast_model_type="histgbdt",
        use_selection=True, use_sfa=True, use_dual=True,
        fusion_mode=fusion_mode,
        fusion_oof_splits=fusion_oof_splits,
        ridge_alpha=1.0,
        histgbdt_max_depth=4, histgbdt_lr=0.05,
        histgbdt_max_iter=500, histgbdt_min_samples_leaf=20,
        histgbdt_l2=1.0,
    )
    ksf.fit(X_train, y_train, X_val, y_val)

    # Report on both val and test
    m_val = ksf.evaluate(X_val, y_val)
    m_test = ksf.evaluate(X_test, y_test)
    elapsed = time.time() - t0

    n_selected = len(ksf.selector_.selected_indices_) if ksf.selector_ else X_train.shape[1]
    alpha_val = ksf.regressor_.alpha_ if ksf.use_dual else None

    results["KSF-Net"] = {
        "val_r2": m_val["r2"], "test_r2": m_test["r2"],
        "val_rmse": m_val["rmse"], "test_rmse": m_test["rmse"],
        "test_nrmse": m_test["nrmse"],
        "time": elapsed, "n_features": n_selected, "alpha": alpha_val,
    }
    print(f"  Val  R2={m_val['r2']:.4f}  RMSE={m_val['rmse']:.4f}")
    print(f"  Test R2={m_test['r2']:.4f}  RMSE={m_test['rmse']:.4f}  NRMSE={m_test['nrmse']:.4f}")
    print(f"  Selected {n_selected}/{len(feat_names)} features, fusion α={alpha_val}")
    print(f"  Time: {elapsed:.1f}s")
    _save_results_checkpoint(results, out_path)

    # --- Ablation variants ---
    print("\n[3/5] Running ablation variants...")
    ablation_configs = {
        "KSF-Net (no selection)": dict(use_selection=False, use_sfa=True, use_dual=True),
        "KSF-Net (no SFA)": dict(use_selection=True, use_sfa=False, use_dual=True),
        "KSF-Net (no dual)": dict(use_selection=True, use_sfa=True, use_dual=False),
        "KSF-Net (selection only)": dict(use_selection=True, use_sfa=False, use_dual=False),
    }

    for name, cfg in ablation_configs.items():
        t0 = time.time()
        model = KSFNet(
            kiv_indices=kiv_idx,
            n_slow=10, n_fast=10,
            stability_threshold=0.4,
            selector_mode=selector_mode,
            max_extra_ratio=max_extra_ratio,
            min_kiv_keep=min_kiv_keep,
            kiv_soft_quantile=kiv_soft_quantile,
            fast_model_type="histgbdt",
            fusion_mode=fusion_mode,
            fusion_oof_splits=fusion_oof_splits,
            ridge_alpha=1.0,
            histgbdt_max_depth=4, histgbdt_lr=0.05,
            histgbdt_max_iter=500, histgbdt_min_samples_leaf=20,
            histgbdt_l2=1.0,
            **cfg,
        )
        model.fit(X_train, y_train, X_val, y_val)
        m_v = model.evaluate(X_val, y_val)
        m_t = model.evaluate(X_test, y_test)
        elapsed = time.time() - t0
        results[name] = {"val_r2": m_v["r2"], "test_r2": m_t["r2"],
                         "val_rmse": m_v["rmse"], "test_rmse": m_t["rmse"],
                         "test_nrmse": m_t["nrmse"], "time": elapsed}
        print(f"  {name}: Val R2={m_v['r2']:.4f}  Test R2={m_t['r2']:.4f}  ({elapsed:.1f}s)")
        _save_results_checkpoint(results, out_path)

    # --- Baselines ---
    if run_baselines:
        print("\n[4/5] Training tuned baselines...")
        baseline_cfgs = prepare_baseline_configs(
            quick_mode=quick_mode,
            include_heavy_baselines=include_heavy_baselines,
        )
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_val_sc = scaler.transform(X_val)
        X_test_sc = scaler.transform(X_test)

        n_random = resolve_n_random(
            quick_mode=quick_mode,
            include_heavy_baselines=include_heavy_baselines,
            n_random_override=n_random_override,
        )
        mode = "quick" if quick_mode else "standard"
        print(f"  Baseline mode={mode}, heavy={include_heavy_baselines}, n_random={n_random}")
        print(f"  Models: {', '.join(baseline_cfgs.keys())}")

        for name, cfg in baseline_cfgs.items():
            try:
                t0 = time.time()
                is_linear = name in ["OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "Huber"]
                X_tr = X_train_sc if is_linear else X_train
                X_va = X_val_sc if is_linear else X_val
                X_te = X_test_sc if is_linear else X_test

                print(f"  -> {name}: tuning and fitting...")

                best_model, best_params, cv_score = tune_model_cv(
                    cfg["model"], cfg["params"], X_tr, y_train,
                    n_splits=3, n_random=n_random,
                )

                y_pred_val = best_model.predict(X_va)
                y_pred_test = best_model.predict(X_te)

                m_v = {"r2": r2_score(y_val, y_pred_val), "rmse": np.sqrt(mean_squared_error(y_val, y_pred_val))}
                m_t = {"r2": r2_score(y_test, y_pred_test),
                       "rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
                       "nrmse": np.sqrt(mean_squared_error(y_test, y_pred_test)) / np.std(y_test)}
                elapsed = time.time() - t0
                results[name] = {
                    "val_r2": m_v["r2"], "test_r2": m_t["r2"],
                    "val_rmse": m_v["rmse"], "test_rmse": m_t["rmse"],
                    "test_nrmse": m_t["nrmse"],
                    "time": elapsed, "best_params": str(best_params), "cv_r2": cv_score,
                }
                print(f"  {name}: Val R2={m_v['r2']:.4f}  Test R2={m_t['r2']:.4f}  CV={cv_score:.4f}  ({elapsed:.1f}s)")
                _save_results_checkpoint(results, out_path)
            except Exception as e:
                print(f"  {name}: FAILED - {e}")
                results[name] = {"test_r2": np.nan, "error": str(e)}
                _save_results_checkpoint(results, out_path)

    # --- Save results ---
    print("\n[5/5] Saving results...")
    results_df = pd.DataFrame(results).T
    results_df.index.name = "model"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df.to_csv(out_path)
    print(f"  Saved to {out_path}")

    # Save selection summary
    if ksf.selector_ is not None:
        sel_df = ksf.selector_.get_selection_summary(feat_names)
        sel_path = RESULTS_DIR / "ksf_fcc_selection.csv"
        sel_df.to_csv(sel_path, index=False)
        print(f"  Selection summary saved to {sel_path}")

    return results


__all__ = [
    "HEAVY_BASELINES",
    "QUICK_BASELINE_KEEP",
    "STANDARD_BASELINE_KEEP",
    "get_baseline_configs",
    "_truncate_param_grid",
    "prepare_baseline_configs",
    "resolve_n_random",
    "tune_model_cv",
    "_save_results_checkpoint",
    "run_experiment_dow",
    "run_experiment_fcc",
]
