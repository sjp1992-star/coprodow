"""Sparse-laboratory feedback sweep (FCC reconstruction).

Each base model is trained on ONLY the surviving (lab-sampled) labels; then
persistence / base-alone / base+ARRC are scored on the FULL hidden test axis
across:

  - lab sampling interval L      (how often a lab sample is taken)
  - lab reporting delay D         (how long until the assay returns)
  - schedule type                 (regular | jittered | dow_matched)
  - corrector mode                (naive|mean_bias|ema|ema_adaptive|ar1|ar1_huber)
  - seed

The base model and the corrector are fit ONCE per (base, seed, schedule,
sparsity) cell; D and mode only affect deployment-time evaluation. The
corrector is fit on the residual series AT THE LAB SAMPLE TIMES (lab-to-lab
cadence), matching how it would be calibrated in a real plant.

Per-cell CSV checkpoint => resumable: completed (base,seed,schedule,param,D,
mode) rows are skipped on restart. The hidden full y is used for SCORING
ONLY, never for training/tuning.

Decision (computed in analysis, not here): deploy base+ARRC if its R2 margin
over persistence >= TAU; else base-alone if its margin >= TAU; else
persistence.

Protocol in brief: README.md, "Evaluation protocol in brief".
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sparse_lab as sl
from arrc import RecursiveResidualCorrector
from oof_residuals import oof_base_residuals
from persistence_baselines import r2_persistence
from run_base_model_swap import RidgeWrapper, HistGBDTWrapper, KSFNetWrapper, load_fcc

TAU = 0.05
ADJUST_SIGMA = 18.0
ALL_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
DEEP_MODELS = ("PatchTST", "iTransformer", "TSMixer")


class DeepWrapper:
    """Multivariate deep base model (PatchTST / iTransformer / TSMixer).

    Each FCC row is a complete (seq_len=10, n_features=15) window, so the deep
    net regresses each window -> y_t independently. Training on a sparse subset
    of windows is therefore methodologically sound (unlike KSF-Net's SFA, which
    needs temporally adjacent rows); the only sparse-lab effect is label count.
    Uses ALL 15 process variables (multivariate), target excluded from input.
    """
    name = "DEEP"

    def __init__(self, name, seed, seq_len=10, n_features=15, max_epochs=80, patience=12):
        from modern_models.patchtst import PatchTST
        from modern_models.itransformer import iTransformer
        from modern_models.tsmixer import TSMixer
        cls = {"PatchTST": PatchTST, "iTransformer": iTransformer, "TSMixer": TSMixer}[name]
        self.name = name
        self.seq_len = seq_len
        self.n_features = n_features
        self.model_ = cls(seed=seed, max_epochs=max_epochs, patience=patience, scale_y=False)

    def fit(self, X, y):
        n = len(X)
        split = max(1, int(0.8 * n))
        self.model_.fit(X[:split], y[:split], X[split:], y[split:],
                        seq_len=self.seq_len, n_features=self.n_features)
        return self

    def predict(self, X):
        return self.model_.predict(X)

# Dow empirical lab-return gap histogram in HOURS, matched to the cleaned Dow
# validation set verified 2026-06-22 (median 1h, P75 2h, P90 3h, tail to 35h;
# 1h 71.5% / 2h 14.2% / 3h 5.2% / 4-6h 6.6% / 7-12h 2.4% / >12h thin). FCC is a
# 10-min process, so 1 Dow hour = 6 FCC steps.
DOW_GAP_HOURS = np.array(
    [1] * 715 + [2] * 142 + [3] * 52 + [4] * 30 + [5] * 20
    + [6] * 11 + [8] * 8 + [10] * 5 + [12] * 5 + [18] * 3 + [24] * 4 + [35] * 1
)

KEY_COLS = ["base_model", "seed", "schedule", "param", "D_steps", "mode"]


class _SkWrap:
    """Minimal fit/predict wrapper for extra traditional bases (broaden the
    base-model coverage of the deployment study). Hyperparameters taken from the
    prior Optuna fair_benchmark (FCC) so the bases are tuned, not defaults."""
    def __init__(self, name, model, scale=False):
        self.name = name
        self._scale = scale
        self.model_ = model
        self.scaler_ = None
        if scale:
            from sklearn.preprocessing import StandardScaler
            self.scaler_ = StandardScaler()

    def fit(self, X, y):
        if self._scale:
            X = self.scaler_.fit_transform(X)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        if self._scale:
            X = self.scaler_.transform(X)
        return self.model_.predict(X)


def make_base(name, seed, kiv_indices, deep_epochs=80):
    if name == "Ridge":
        return RidgeWrapper()
    if name == "HistGBDT":
        return HistGBDTWrapper(random_state=seed)
    if name == "KSF-Net":
        return KSFNetWrapper(dataset="fcc", seed=seed, kiv_indices=kiv_indices)
    if name == "ElasticNet":
        # Fair tuning (2026-07-10): fixed alpha replaced by causal ElasticNetCV,
        # matching Ridge (RidgeCV) and Lasso (LassoCV). Selection on TRAIN only.
        from sklearn.linear_model import ElasticNetCV
        from sklearn.model_selection import TimeSeriesSplit
        return _SkWrap("ElasticNet", ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
            cv=TimeSeriesSplit(5), max_iter=5000, n_jobs=-1,
            random_state=seed), scale=True)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return _SkWrap("RandomForest", RandomForestRegressor(
            n_estimators=250, max_depth=15, min_samples_leaf=15,
            max_features=0.719, n_jobs=-1, random_state=seed))
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return _SkWrap("XGBoost", XGBRegressor(
            n_estimators=273, max_depth=4, learning_rate=0.0625, subsample=0.717,
            colsample_bytree=0.747, n_jobs=-1, random_state=seed, verbosity=0))
    if name == "Huber":
        from sklearn.linear_model import HuberRegressor
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score

        class _HuberCV:
            """Huber that self-selects (epsilon, alpha) causally. fit() runs a
            rolling-origin (TimeSeriesSplit) grid search on the
            surviving TRAIN labels ONLY, keeps the (epsilon, alpha) with the best
            mean CV R2, then refits on the full train set -- a fair tuning before
            the model is judged, not an arbitrary epsilon."""
            # alpha spans six orders of magnitude, matching RidgeCV's range.
            # A grid capped at 1e-1 left Huber degenerate on Dow (static -0.44);
            # with alpha=1e4 it reaches +0.50. The regularisation range was the
            # problem, not the robust loss.
            EPS_GRID = [1.35, 2.0]
            ALPHA_GRID = [1e-2, 1e0, 1e2, 1e4]

            def __init__(self, seed):
                self.seed = seed
                self.model_ = None
                self.epsilon_ = None
                self.alpha_ = None

            def fit(self, X, y):
                X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
                n_samples = X.shape[0]
                n_splits = 3 if n_samples >= 6 else max(2, min(3, n_samples // 2))
                if n_samples < 6:
                    self.model_ = HuberRegressor(max_iter=500).fit(X, y)
                    self.epsilon_, self.alpha_ = self.model_.epsilon, self.model_.alpha
                    return self
                kf = TimeSeriesSplit(n_splits=n_splits)
                best, best_score = (1.35, 1e-3), -np.inf
                for eps in self.EPS_GRID:
                    for al in self.ALPHA_GRID:
                        try:
                            sc = cross_val_score(
                                HuberRegressor(epsilon=eps, alpha=al, max_iter=500),
                                X, y, cv=kf, scoring="r2")
                            mscore = float(np.mean(sc))
                        except Exception:  # noqa: BLE001
                            mscore = -np.inf
                        if mscore > best_score:
                            best_score, best = mscore, (eps, al)
                self.model_ = HuberRegressor(
                    epsilon=best[0], alpha=best[1], max_iter=500).fit(X, y)
                self.epsilon_, self.alpha_ = best
                if os.environ.get("SPARSE_LAB_TUNE_VERBOSE"):
                    print(f"[tune Huber] n={n_samples} -> epsilon={best[0]} "
                          f"alpha={best[1]} (cvR2={best_score:.4f})", flush=True)
                return self

            def predict(self, X):
                return self.model_.predict(X)

        return _SkWrap("Huber", _HuberCV(seed), scale=True)
    if name == "Lasso":
        from sklearn.linear_model import LassoCV
        # self-selects alpha causally via internal 5-fold CV on the surviving
        # TRAIN labels ONLY (rolling-origin TimeSeriesSplit); the
        # _SkWrap scaler is fit on the same train rows before the CV.
        from sklearn.model_selection import TimeSeriesSplit as _TSS
        return _SkWrap("Lasso", LassoCV(
            alphas=None, cv=_TSS(5), max_iter=5000, n_jobs=-1, random_state=seed), scale=True)
    if name == "PLS":
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score

        class _PLS1D(PLSRegression):
            # PLSRegression.predict returns a 2D (n,1) column; ravel to 1D so the
            # output matches the other bases (the sweep does np.asarray(...) and
            # then indexes predictions with a 1D boolean mask).
            def predict(self, X, copy=True):
                return super().predict(X, copy=copy).ravel()

        class _PLSCV:
            """PLS that self-selects n_components causally. fit() runs a 5-fold
            rolling-origin CV over a small n_components
            grid on the surviving TRAIN labels ONLY, keeps the n_components with
            the best mean CV R2, then refits _PLS1D on the full train set. A fixed
            large n_components is degenerate on collinear features; CV picks a
            sensible latent dimension for each fitted cell."""
            def __init__(self, seed):
                self.seed = seed
                self.model_ = None
                self.n_components_ = None

            def fit(self, X, y):
                X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
                n_samples, n_features = X.shape
                grid = [2, 3, 4, 5, 6, 8, 10]
                n_splits = 5 if n_samples >= 10 else max(2, min(5, n_samples // 2))
                min_fold_train = n_samples - int(np.ceil(n_samples / max(n_splits, 2)))
                cap = min(n_features - 1, min_fold_train - 1)
                cand = [k for k in grid if 1 <= k <= cap]
                if n_samples < 6 or n_features < 3 or not cand:
                    nc = max(1, min(3, n_features - 1))
                    self.model_ = _PLS1D(n_components=nc).fit(X, y)
                    self.n_components_ = nc
                    return self
                kf = TimeSeriesSplit(n_splits=n_splits)
                best_nc, best_score = cand[0], -np.inf
                for k in cand:
                    try:
                        sc = cross_val_score(_PLS1D(n_components=k), X, y,
                                             cv=kf, scoring="r2")
                        mscore = float(np.mean(sc))
                    except Exception:  # noqa: BLE001
                        mscore = -np.inf
                    if mscore > best_score:
                        best_score, best_nc = mscore, k
                self.model_ = _PLS1D(n_components=best_nc).fit(X, y)
                self.n_components_ = best_nc
                if os.environ.get("SPARSE_LAB_TUNE_VERBOSE"):
                    print(f"[tune PLS] n={n_samples} p={n_features} "
                          f"-> n_components={best_nc} (cvR2={best_score:.4f})", flush=True)
                return self

            def predict(self, X):
                return self.model_.predict(X)

        return _SkWrap("PLS", _PLSCV(seed), scale=True)
    if name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return _SkWrap("ExtraTrees", ExtraTreesRegressor(
            n_estimators=250, max_depth=15, min_samples_leaf=15,
            max_features=0.719, n_jobs=-1, random_state=seed))
    if name in DEEP_MODELS:
        # NOTE: do NOT run deep models through THIS runner -- it imports sklearn
        # (via run_base_model_swap) at module load, and on macOS importing
        # sklearn before PyTorch training corrupts torch memory (hard crash).
        # Use src/run_sparse_lab_deep.py (torch-first, sklearn-free) instead.
        raise ValueError(
            f"{name!r} is a deep model: run it via run_sparse_lab_deep.py "
            "(this runner imports sklearn first, which crashes torch on macOS)."
        )
    raise ValueError(f"unknown base model {name!r}")


def build_masks(schedule, param, n_tr, n_te, seed):
    """Return (train_mask, test_mask). Schedule is a function of time only."""
    if schedule in ("regular", "jittered", "block"):
        L = int(param)
        jf = 0.5 if schedule == "jittered" else 0.0
        mtr = sl.make_lab_schedule(n_tr, L, schedule, seed=seed, jitter_frac=jf)
        mte = sl.make_lab_schedule(n_te, L, schedule, seed=seed + 1000, jitter_frac=jf)
    elif schedule == "dow_matched":
        m = int(param)
        intervals = np.maximum(1, (DOW_GAP_HOURS * 6 * m).astype(int))
        mtr = sl.make_lab_schedule(n_tr, 0, "dow_matched", seed=seed, dow_intervals=intervals)
        mte = sl.make_lab_schedule(n_te, 0, "dow_matched", seed=seed + 1000, dow_intervals=intervals)
    elif schedule == "random_uniform":
        prob = float(param) / 100.0          # param is retention PERCENT (10 -> 0.10)
        mtr = sl.make_lab_schedule(n_tr, 0, "random_uniform", seed=seed, p=prob)
        mte = sl.make_lab_schedule(n_te, 0, "random_uniform", seed=seed + 1000, p=prob)
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    return mtr, mte


def mean_gap_hours(mask):
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return float("nan")
    return float(np.mean(np.diff(idx))) / 6.0


def sparsity_specs(L_steps, dow_scales, schedules, retention_pcts=None):
    specs = []
    if "regular" in schedules:
        specs += [("regular", L) for L in L_steps]
    if "jittered" in schedules:
        specs += [("jittered", L) for L in L_steps]
    if "block" in schedules:
        specs += [("block", L) for L in L_steps]
    if "dow_matched" in schedules:
        specs += [("dow_matched", m) for m in dow_scales]
    if "random_uniform" in schedules:
        specs += [("random_uniform", pct) for pct in (retention_pcts or [])]
    return specs


def _metrics(y_true, y_pred):
    return sl._metrics(y_true, y_pred)


def run(args):
    t0 = time.time()
    data = load_fcc()
    Xtr, Xte = data["X_train"], data["X_test"]
    ytr, yte = data["y_train"], data["y_test"]
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    dense_online_pers = r2_persistence(yte, ytr, 1)
    print(f"[setup] FCC train={n_tr} test={n_te}  dense-online persistence lag1 R2={dense_online_pers:.4f}", flush=True)

    L_steps = [int(round(h * 6)) for h in args.L_hours]
    D_steps = [int(round(h * 6)) for h in args.D_hours]
    specs = sparsity_specs(L_steps, args.dow_scales, args.schedules, args.retention_pcts)
    if args.train_retention_fix is not None or args.feedback_retention_fix is not None:
        # decoupling runs are defined on the retention axis only
        specs = [(sch, par) for (sch, par) in specs if sch == "random_uniform"]

    out_path = args.out
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        done = set(map(tuple, prev[KEY_COLS].values.tolist()))
        print(f"[resume] {len(done)} rows already present in {out_path}", flush=True)

    header_written = os.path.exists(out_path)
    n_cells = len(args.bases) * len(args.seeds) * len(specs)
    cell_i = 0
    for base in args.bases:
        for seed in args.seeds:
            for (schedule, param) in specs:
                cell_i += 1
                tag = f"{base}/seed{seed}/{schedule}/{param}"
                mtr, mte = build_masks(schedule, param, n_tr, n_te, seed)
                if args.train_retention_fix is not None:
                    # cell X: base trained on a FIXED dense label mask; the swept
                    # param only controls the deployment feedback density
                    mtr, _ = build_masks("random_uniform", args.train_retention_fix,
                                         n_tr, n_te, seed)
                if args.feedback_retention_fix is not None:
                    # cell Y: feedback fixed; param controls training density only
                    _, mte = build_masks("random_uniform", args.feedback_retention_fix,
                                         n_tr, n_te, seed)
                tr_idx = np.flatnonzero(mtr)
                n_lab = len(tr_idx)
                L_eff = mean_gap_hours(mtr)

                # skip cell if every (D,mode) row already done
                cell_rows_needed = [
                    (base, seed, schedule, param, D, mode)
                    for D in D_steps for mode in ALL_MODES
                ]
                if all(r in done for r in cell_rows_needed):
                    print(f"[skip {cell_i}/{n_cells}] {tag} (done)", flush=True)
                    continue
                if n_lab < args.min_labels:
                    print(f"[skip {cell_i}/{n_cells}] {tag} n_lab={n_lab} < min_labels", flush=True)
                    continue

                ct = time.time()
                try:
                    with np.errstate(all="ignore"):
                        model = make_base(base, seed, kiv, deep_epochs=args.deep_epochs)
                        model.fit(Xtr[tr_idx], ytr[tr_idx])
                        yb_tr = np.asarray(model.predict(Xtr), dtype=float)
                        yb_te = np.asarray(model.predict(Xte), dtype=float)
                except Exception as e:  # noqa: BLE001
                    print(f"[FAIL {cell_i}/{n_cells}] {tag}: {type(e).__name__}: {e}", flush=True)
                    continue

                prior = float(ytr[tr_idx][-1])
                base_offline_r2 = float(_metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"])  # in-sample fit quality
                m_base_test = _metrics(yte, yb_te)                                    # full-axis, for the log line only

                # Calibrate the corrector on OUT-OF-FOLD (rolling-origin) base
                # residuals, not in-sample residuals. Deployment predictions yb_te are
                # unchanged (still the full-data fit), so the static base side is
                # unaffected; only the corrector calibration (-> arrc) moves.
                def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv, _e=args.deep_epochs):
                    m = make_base(_b, _s, _k, deep_epochs=_e)
                    m.fit(X_tr, y_tr)
                    return m.predict(X_te)
                with np.errstate(all="ignore"):
                    y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)

                # fit one corrector per mode on the OOF residual series
                correctors = {}
                for mode in ALL_MODES:
                    c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
                    with np.errstate(all="ignore"):
                        c.fit(y_oof, yb_oof)
                    correctors[mode] = c

                rows = []
                for D in D_steps:
                    # Honest scoring on the genuinely-hidden points. honest_eval_mask
                    # drops steps that self-score the just-returned lab value (src==t,
                    # only at D=0). At D>=1 the mask is all-True (numbers unchanged).
                    # base / persistence / arrc share the same hidden support.
                    eval_mask = sl.honest_eval_mask(mte, D, n_te)
                    pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
                    m_pers = _metrics(yte[eval_mask], pers[eval_mask])
                    m_base_eval = _metrics(yte[eval_mask], yb_te[eval_mask])
                    for mode in ALL_MODES:
                        if (base, seed, schedule, param, D, mode) in done:
                            continue
                        with np.errstate(all="ignore"):
                            arrc = sl.sparse_arrc(yb_te, yte, mte, D, correctors[mode])
                        m_arrc = _metrics(yte[eval_mask], arrc[eval_mask])
                        rows.append({
                            "base_model": base, "seed": seed, "schedule": schedule,
                            "param": param, "D_steps": D, "mode": mode,
                            "L_eff_hours": round(L_eff, 3), "D_hours": round(D / 6.0, 3),
                            "n_train_labels": n_lab, "n_eval": int(eval_mask.sum()),
                            "ema_alpha": getattr(correctors[mode], "ema_alpha", np.nan),
                            "base_offline_r2": round(base_offline_r2, 5),
                            "base_test_r2": round(m_base_eval["r2"], 5),
                            "persistence_r2": round(m_pers["r2"], 5),
                            "arrc_r2": round(m_arrc["r2"], 5),
                            "arrc_minus_pers": round(m_arrc["r2"] - m_pers["r2"], 5),
                            "base_minus_pers": round(m_base_eval["r2"] - m_pers["r2"], 5),
                            "arrc_rmse": round(m_arrc["rmse"], 5),
                            "persistence_rmse": round(m_pers["rmse"], 5),
                            "dense_online_pers_r2": round(dense_online_pers, 5),
                        })
                if rows:
                    df = pd.DataFrame(rows)
                    df.to_csv(out_path, mode="a", header=not header_written, index=False)
                    header_written = True
                    for r in rows:
                        done.add(tuple(r[c] for c in KEY_COLS))
                dt = time.time() - ct
                print(f"[ok {cell_i}/{n_cells}] {tag} n_lab={n_lab} L_eff={L_eff:.2f}h "
                      f"base_test={m_base_test['r2']:.3f} +{len(rows)} rows ({dt:.1f}s)", flush=True)

    print(f"[done] total {time.time()-t0:.0f}s -> {out_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bases", nargs="+", default=["Ridge", "HistGBDT", "KSF-Net"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--L-hours", nargs="+", type=float, default=[0.5, 1, 2, 4, 8, 12, 24, 48])
    p.add_argument("--D-hours", nargs="+", type=float, default=[0, 1, 3, 6, 12])
    p.add_argument("--dow-scales", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--retention-pcts", nargs="+", type=float,
                   default=[50, 30, 20, 10, 5, 3, 2, 1],
                   help="random_uniform: per-step lab retention in PERCENT")
    p.add_argument("--schedules", nargs="+", default=["regular", "jittered", "dow_matched"])
    p.add_argument("--min-labels", type=int, default=60)
    p.add_argument("--train-retention-fix", type=float, default=None,
                   help="decoupling cell X: fix the TRAINING label retention at this "
                        "percent while param sweeps the deployment feedback retention "
                        "(random_uniform specs only)")
    p.add_argument("--feedback-retention-fix", type=float, default=None,
                   help="decoupling cell Y: fix the deployment FEEDBACK retention at "
                        "this percent while param sweeps the training retention")
    p.add_argument("--deep-epochs", type=int, default=80)
    p.add_argument("--out", default="results/sparse_lab/fcc_sparse_lab_sweep.csv")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    run(a)
