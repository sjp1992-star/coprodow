#!/usr/bin/env python3
"""Experiment A: Base-model swap for recursive residual correction.

Research Question: Does the choice of offline base model matter once we add
the adaptive recursive correction layer? (Tests hypothesis H1.)

Design:
  - Train N different base models offline (Ridge, HistGBDT, KSF-Net, PatchTST, TSMixer)
  - Compute each base model's predictions on train + val (+ test for FCC)
  - Fit RecursiveResidualCorrector (mode="ema_adaptive") on training residuals
  - Evaluate deployed performance under delayed feedback protocol on val/test
  - Compare offline R² vs deployed R² across base models

Expected under H1:
  - Offline R² varies widely across base models
  - Deployed R² converges (correction dominates)
  - Proves "base model doesn't matter, correction does"

Usage:
    python run_base_model_swap.py --dataset dow --seeds 42 52 62
    python run_base_model_swap.py --dataset fcc --seeds 42 52 62
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Ensure reproducibility and avoid torch conflicts at import time
os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "0")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent.parent
OUT_DIR = SRC_DIR.parent / "results" / "base_model_swap"  # release: inside the repository (same folder in the bundle layout)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import from ksf_net (this brings the RecursiveResidualCorrector and loaders)
from ksf_net import (
    RecursiveResidualCorrector,
    KSFNet,
    load_dow_data,
    load_fcc_data,
    prepare_dow_features,
    resolve_kiv_indices,
    _filter_windowed_kiv_indices,
    DOW_KIVS,
    FCC_KIVS,
)


# =============================================================================
# Base model wrappers — unified fit/predict interface
# =============================================================================
class BaseModelWrapper:
    """Unified interface: fit(X_train, y_train) → predict(X)."""
    name: str = "BASE"

    def fit(self, X_train, y_train):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class RidgeWrapper(BaseModelWrapper):
    name = "Ridge"

    def __init__(self, alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import TimeSeriesSplit
        self.alphas = alphas
        self.scaler_ = StandardScaler()
        # Rolling-origin CV, not RidgeCV's default generalized (leave-one-out) CV.
        # Fixed 2026-07-10: LOO on autocorrelated process rows barely penalises an
        # over-fitted model, so GCV selected alpha ~ 0.3 out of a grid reaching
        # 1e4, i.e. essentially OLS on 264 collinear lag features. On Dow that is
        # unbounded: the validation period contains secondary-column temperature
        # excursions far outside the range covered by the 1585 labelled assays,
        # and the resulting predictions ran from -44 to +70 impurity units
        # (validation R2 = -28.4). With rolling-origin CV Ridge selects alpha=1e3
        # and scores 0.44. TimeSeriesSplit is what oof_residuals.py already uses
        # and what the project convention requires; the change moves FCC's Ridge
        # by less than 0.01 R2.
        self.model_ = RidgeCV(alphas=list(alphas), cv=TimeSeriesSplit(5))

    def fit(self, X_train, y_train):
        Xs = self.scaler_.fit_transform(X_train)
        self.model_.fit(Xs, y_train)
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))


class HistGBDTWrapper(BaseModelWrapper):
    name = "HistGBDT"

    def __init__(self, loss="squared_error", max_depth=4, learning_rate=0.05,
                 max_iter=300, min_samples_leaf=20, l2_regularization=1.0,
                 random_state=42):
        self.model_ = HistGradientBoostingRegressor(
            loss=loss,
            max_depth=max_depth,
            learning_rate=learning_rate,
            max_iter=max_iter,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )

    def fit(self, X_train, y_train):
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class KSFNetWrapper(BaseModelWrapper):
    name = "KSF-Net"

    def __init__(self, dataset: str, seed: int = 42, kiv_indices=None):
        self.dataset = dataset
        self.seed = seed
        self.kiv_indices = kiv_indices or []
        self.model_: KSFNet | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        # Use the existing KSFNet defaults tuned per-dataset
        if self.dataset == "dow":
            params = dict(
                kiv_indices=self.kiv_indices,
                n_slow=8, n_fast=8,
                stability_threshold=0.5,
                slow_model_type="ridge", fast_model_type="histgbdt",
                use_selection=True, use_sfa=False, use_dual=True,
                fusion_mode="alpha",
                ridge_alpha=1.0,
                histgbdt_max_depth=4, histgbdt_lr=0.05, histgbdt_max_iter=300,
                histgbdt_min_samples_leaf=20, histgbdt_l2=1.0,
                histgbdt_loss="absolute_error",
                use_recursive_correction=False,
                random_state=self.seed,
            )
        else:  # fcc
            params = dict(
                kiv_indices=self.kiv_indices,
                n_slow=10, n_fast=10,
                stability_threshold=0.5,
                slow_model_type="ridge", fast_model_type="histgbdt",
                use_selection=True, use_sfa=True, use_dual=True,
                fusion_mode="alpha",
                ridge_alpha=1.0,
                histgbdt_max_depth=4, histgbdt_lr=0.05, histgbdt_max_iter=300,
                histgbdt_min_samples_leaf=20, histgbdt_l2=1.0,
                use_recursive_correction=False,
                random_state=self.seed,
            )
        self.model_ = KSFNet(**params)
        # KSFNet.fit needs val split; if not provided, split from train
        if X_val is None or y_val is None:
            n = len(X_train)
            split = int(0.8 * n)
            self.model_.fit(X_train[:split], y_train[:split],
                            X_train[split:], y_train[split:])
        else:
            self.model_.fit(X_train, y_train, X_val, y_val)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# =============================================================================
# Data loaders
# =============================================================================
def load_dow(identification: str = "certified", remove_y_spikes: bool = True):
    train_df, val_df = load_dow_data(remove_y_spikes=remove_y_spikes, remove_interpolated_y=True,
                                     identification=identification)
    X_train, X_val, y_train, y_val, feat_names, t_train, t_val = prepare_dow_features(
        train_df, val_df, n_lags=5, return_times=True
    )
    kiv_idx = resolve_kiv_indices(DOW_KIVS, feat_names)
    return {
        "X_train": np.asarray(X_train, dtype=float),
        "X_val":   np.asarray(X_val, dtype=float),
        "X_test":  None,
        "y_train": np.asarray(y_train, dtype=float),
        "y_val":   np.asarray(y_val, dtype=float),
        "y_test":  None,
        "feat_names": feat_names,
        "kiv_indices": kiv_idx,
        # assay times in hours; one row of X is one laboratory assay, not one hour
        "t_train": np.asarray(t_train, dtype=float),
        "t_val":   np.asarray(t_val, dtype=float),
    }


def load_fcc():
    X_tr, X_va, X_te, y_tr, y_va, y_te, fnames = load_fcc_data(window_size=10)
    kiv_idx_all = resolve_kiv_indices(FCC_KIVS, fnames)
    # Keep only recent window positions as KIVs
    kiv_idx = _filter_windowed_kiv_indices(kiv_idx_all, fnames, keep_recent_steps=3)
    return {
        "X_train": np.asarray(X_tr, dtype=float),
        "X_val":   np.asarray(X_va, dtype=float),
        "X_test":  np.asarray(X_te, dtype=float),
        "y_train": np.asarray(y_tr, dtype=float),
        "y_val":   np.asarray(y_va, dtype=float),
        "y_test":  np.asarray(y_te, dtype=float),
        "feat_names": fnames,
        "kiv_indices": kiv_idx,
    }


# =============================================================================
# Core experiment
# =============================================================================
def lag1_autocorrelation(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 2:
        return 0.0
    x_c = x - np.mean(x)
    denom = float(np.dot(x_c, x_c))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(x_c[:-1], x_c[1:]) / denom)


def run_one_base_model(
    wrapper: BaseModelWrapper,
    data: dict,
    delays: list,
    correction_mode: str = "ema_adaptive",
    phi_clip: float = 0.95,
    adjust_sigma: float = 18.0,
    eval_split: str = "val",  # "val" or "test"
) -> list:
    """Train one base model, fit corrector, evaluate on eval_split across delays."""
    rows = []
    t0 = time.time()

    # Fit base model
    if isinstance(wrapper, KSFNetWrapper):
        wrapper.fit(
            data["X_train"], data["y_train"],
            X_val=data["X_val"], y_val=data["y_val"],
        )
    else:
        wrapper.fit(data["X_train"], data["y_train"])
    fit_time = time.time() - t0

    # Offline predictions (for fitting corrector and offline metric)
    y_train_pred = wrapper.predict(data["X_train"])
    train_residuals = data["y_train"] - y_train_pred
    train_resid_acf1 = lag1_autocorrelation(train_residuals)
    train_y_acf1 = lag1_autocorrelation(data["y_train"])

    # Select evaluation target
    if eval_split == "val":
        X_eval = data["X_val"]
        y_eval = data["y_val"]
    elif eval_split == "test":
        if data["X_test"] is None:
            raise ValueError("No test split available")
        X_eval = data["X_test"]
        y_eval = data["y_test"]
    else:
        raise ValueError(f"bad eval_split: {eval_split}")

    # Offline (no correction) baseline
    y_eval_pred = wrapper.predict(X_eval)
    r2_offline = r2_score(y_eval, y_eval_pred)
    rmse_offline = float(np.sqrt(mean_squared_error(y_eval, y_eval_pred)))

    # Fit corrector on training residuals
    corrector = RecursiveResidualCorrector(
        phi_clip=phi_clip,
        max_abs_adjust_sigma=adjust_sigma,
        mode=correction_mode,
    )
    corrector.fit(data["y_train"], y_train_pred)

    # Evaluate for each delay
    for delay in delays:
        y_corr = corrector.apply(
            y_eval_pred,
            y_observed_for_update=y_eval,
            feedback_delay=delay,
        )
        r2_corr = r2_score(y_eval, y_corr)
        rmse_corr = float(np.sqrt(mean_squared_error(y_eval, y_corr)))
        rows.append({
            "base_model": wrapper.name,
            "correction": correction_mode,
            "delay": int(delay),
            "eval_split": eval_split,
            "r2_offline": r2_offline,
            "rmse_offline": rmse_offline,
            "r2_corrected": r2_corr,
            "rmse_corrected": rmse_corr,
            "gain_r2": r2_corr - r2_offline,
            "train_resid_acf1": train_resid_acf1,
            "train_y_acf1": train_y_acf1,
            "fit_time_s": fit_time,
            "ema_alpha_selected": getattr(corrector, "ema_alpha", None),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dow", "fcc", "both"], default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--delays", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--correction", default="ema_adaptive")
    parser.add_argument("--models", nargs="+",
                        default=["Ridge", "HistGBDT", "KSF-Net"],
                        help="Which base models to include. Subset of "
                             "{Ridge, HistGBDT, KSF-Net}")
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()

    datasets = ["dow", "fcc"] if args.dataset == "both" else [args.dataset]
    all_rows = []

    for ds in datasets:
        print(f"\n{'='*60}\n  Dataset: {ds.upper()}\n{'='*60}", flush=True)
        data = load_dow() if ds == "dow" else load_fcc()
        eval_split = "test" if (ds == "fcc" and data["X_test"] is not None) else "val"

        print(f"  Train: {data['X_train'].shape}  "
              f"Val: {data['X_val'].shape}  "
              f"Test: {None if data['X_test'] is None else data['X_test'].shape}",
              flush=True)
        print(f"  y_train ACF(1) = {lag1_autocorrelation(data['y_train']):.4f}",
              flush=True)

        for seed in args.seeds:
            print(f"\n  --- seed={seed} ---", flush=True)
            np.random.seed(seed)

            for model_name in args.models:
                t0 = time.time()
                if model_name == "Ridge":
                    wrapper = RidgeWrapper()
                elif model_name == "HistGBDT":
                    loss = "absolute_error" if ds == "dow" else "squared_error"
                    wrapper = HistGBDTWrapper(loss=loss, random_state=seed)
                elif model_name == "KSF-Net":
                    wrapper = KSFNetWrapper(
                        dataset=ds, seed=seed,
                        kiv_indices=data["kiv_indices"],
                    )
                else:
                    print(f"    SKIP unknown model: {model_name}", flush=True)
                    continue

                try:
                    rows = run_one_base_model(
                        wrapper, data,
                        delays=args.delays,
                        correction_mode=args.correction,
                        eval_split=eval_split,
                    )
                    for r in rows:
                        r["dataset"] = ds
                        r["seed"] = seed
                        all_rows.append(r)

                    # Print one-line summary
                    r_off = rows[0]["r2_offline"]
                    gains = [r["gain_r2"] for r in rows]
                    mean_gain = float(np.mean(gains))
                    dt = time.time() - t0
                    print(f"    {model_name:10s}  "
                          f"R²_off={r_off:.4f}  "
                          f"mean gain={mean_gain:+.4f}  "
                          f"fit={dt:.1f}s", flush=True)
                except Exception as e:
                    import traceback
                    print(f"    {model_name:10s}  FAILED: {e}", flush=True)
                    traceback.print_exc()

    # Save results
    df = pd.DataFrame(all_rows)
    tag = args.tag
    date_str = time.strftime("%Y-%m-%d")
    out_csv = OUT_DIR / f"base_model_swap_{args.dataset}_{tag}_{date_str}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n\nSaved: {out_csv}", flush=True)

    # Summary table: mean across seeds
    if not df.empty:
        agg = df.groupby(["dataset", "base_model", "delay"]).agg(
            r2_offline_mean=("r2_offline", "mean"),
            r2_offline_std=("r2_offline", "std"),
            r2_corrected_mean=("r2_corrected", "mean"),
            r2_corrected_std=("r2_corrected", "std"),
            gain_mean=("gain_r2", "mean"),
            gain_std=("gain_r2", "std"),
            n_seeds=("seed", "nunique"),
        ).reset_index()
        out_summary = OUT_DIR / f"base_model_swap_summary_{args.dataset}_{tag}_{date_str}.csv"
        agg.to_csv(out_summary, index=False)
        print(f"Summary: {out_summary}", flush=True)

        # Pretty print
        print("\n" + "="*80)
        print(f"  SUMMARY (mean over {df['seed'].nunique()} seeds)")
        print("="*80)
        for ds in agg["dataset"].unique():
            sub = agg[agg["dataset"] == ds]
            print(f"\n  {ds.upper()}:")
            print(f"  {'model':12s}  {'delay':>5s}  {'R² offline':>12s}  "
                  f"{'R² corrected':>14s}  {'gain':>10s}")
            for _, row in sub.iterrows():
                print(f"  {row['base_model']:12s}  {row['delay']:5d}  "
                      f"{row['r2_offline_mean']:8.4f} ± {row['r2_offline_std']:.4f}  "
                      f"{row['r2_corrected_mean']:8.4f} ± {row['r2_corrected_std']:.4f}  "
                      f"{row['gain_mean']:+8.4f}")


if __name__ == "__main__":
    main()
