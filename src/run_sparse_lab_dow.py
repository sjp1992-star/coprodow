"""Sparse-laboratory feedback sweep for DOW -- apples-to-apples with the FCC
sparse-lab study (2026-06-23).

Goal: put Dow on the SAME (persistence R^2, deploy margin) coordinate system as
the FCC sparse-lab reconstruction, so a regime-dummy regression can legitimately
test "one quantitative law" vs "two regimes" and re-derive the F statistic that
could not be reproduced from the FCC-only CSVs.

KEY DIFFERENCE FROM FCC. FCC has a dense online target, so the sparse-lab masks a
dense y and scores on the full 10-min axis. Dow's target is irregular real lab, so
there is NO dense ground truth. We therefore treat the Dow VALIDATION assay series
as the timeline, indexed in ASSAY order. Everything else is identical to the FCC
runner and reuses the SAME sparse_lab.py operators (ZOH persistence of the last
returned sampled label; corrector driven by returned-lab residuals):

  - base model trained on ONLY the surviving (sub-sampled) TRAIN assays;
  - persistence / base-alone / base+ARRC scored on the VAL series, at every real
    assay (every scored point has genuine ground truth -- cleaner than FCC, where
    between-lab points are also scored);
  - L = lab sampling interval in assays; D = reporting delay in assays.

ONE OBSERVATION IS ONE ASSAY (corrected 2026-07-10). Until then the loader kept
~61% of the hourly interpolation artefacts as if they were measurements, so an
"observation" was an hour and D=1 meant one-hour-old feedback -- which is why the
adaptive EMA gain pinned to the top of its grid and persistence looked unbeatable.
With the assays recovered (`dow_events`), one observation is a real laboratory
value: the median gap is 5.8 h in training and 6.8 h in validation, about four
assays a day. The canonical real-cadence cell -- schedule=regular, L=1, D=1 -- is
then exactly Qin's OBL setting: the correction at assay i uses the residual of
assay i-1, the most recent value that has returned.

`assay_gap_mean_h` / `assay_gap_median_h` record the realised feedback staleness in
hours. `L_eff_hours` and `D_hours` stay in ASSAY units, as the FCC runner and
analyze_sparse_lab.py expect (the column names predate the fix).

Per-cell CSV checkpoint => resumable. The single pre-committed corrector mode for
the headline is ema_adaptive; all seven modes are emitted (including `qin_obl`,
Qin's own K = 1/(n+1) rule) so analyze_sparse_lab.py processes this CSV
identically, and best-of-N stays a diagnostic oracle only.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sparse_lab as sl
from arrc import RecursiveResidualCorrector
from oof_residuals import oof_base_residuals
from persistence_baselines import r2_persistence
from run_base_model_swap import RidgeWrapper, HistGBDTWrapper, KSFNetWrapper, load_dow

TAU = 0.05
ADJUST_SIGMA = 18.0
ALL_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
KEY_COLS = ["base_model", "seed", "schedule", "param", "D_steps", "mode"]


class _SkWrap:
    """fit/predict wrapper for the extra traditional bases (broadens base-model
    coverage to match the FCC sweep). Every tuned base selects its hyperparameters
    by ROLLING-ORIGIN cross-validation (TimeSeriesSplit) on the training assays --
    the same splitter oof_residuals.py uses, and the only one consistent with the
    project's no-shuffle convention. Reference points on Dow validation: the
    Challenge's static PLS scores R2=0.6979 and Qin's LARS Q2=0.681."""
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


def make_base(name, seed, kiv_indices):
    """Dow-appropriate base configs (HistGBDT uses MAE; KSF-Net uses dataset='dow',
    which sets use_sfa=False -- so the SFA-on-sparse-rows failure that broke FCC
    KSF-Net does not arise here)."""
    if name == "Ridge":
        return RidgeWrapper()
    if name == "HistGBDT":
        return HistGBDTWrapper(loss="absolute_error", random_state=seed)
    if name == "KSF-Net":
        return KSFNetWrapper(dataset="dow", seed=seed, kiv_indices=kiv_indices)
    if name == "ElasticNet":
        # ElasticNetCV picks (alpha, l1_ratio) on the TRAIN assays only.
        # KFold(5, shuffle=False) is what ElasticNetCV already does by default, so
        # naming it explicitly changed nothing: it still selected alpha=7.6e-4,
        # essentially unregularised, and predicted -21 to +61 impurity units on the
        # validation excursions (R2 = -19.2). With rolling-origin CV it selects
        # alpha=0.10 and scores 0.51.
        from sklearn.linear_model import ElasticNetCV
        from sklearn.model_selection import TimeSeriesSplit
        return _SkWrap("ElasticNet", ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
            cv=TimeSeriesSplit(5), max_iter=5000, n_jobs=-1,
            random_state=seed), scale=True)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return _SkWrap("RandomForest", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed))
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return _SkWrap("XGBoost", XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=seed, verbosity=0))
    if name == "Huber":
        from sklearn.linear_model import HuberRegressor
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score

        class _HuberCV:
            """Huber that self-selects (epsilon, alpha) causally. fit() runs a
            rolling-origin grid search on the surviving TRAIN assays ONLY, keeps
            the (epsilon, alpha) with the best mean CV R2, then refits on the full
            train set. Huber may still be weak on drifting Dow -- that is a fair
            result once tuned, not an artefact of an arbitrary epsilon."""
            # alpha spans six orders of magnitude, matching the range RidgeCV
            # searches. A grid capped at 1e-1 leaves Huber badly under-regularised
            # on these collinear features; the robust loss is not the problem, the
            # regularisation range was.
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
        from sklearn.model_selection import TimeSeriesSplit
        # self-selects alpha by rolling-origin CV on the surviving TRAIN assays
        # ONLY; the _SkWrap scaler is fit on the same train rows before the CV.
        return _SkWrap("Lasso", LassoCV(
            alphas=None, cv=TimeSeriesSplit(5), max_iter=5000, n_jobs=-1,
            random_state=seed), scale=True)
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
            """PLS that self-selects n_components causally. fit() runs a
            rolling-origin CV over a small n_components grid on the surviving TRAIN
            assays ONLY, keeps the n_components with the best mean CV R2, then
            refits _PLS1D on the full train set. Fixed n_components=10 is degenerate
            on Dow's raw collinear features; CV recovers ~3 components, which is the
            configuration Qin reports (PLS Q2=0.508, Challenge PLS R2=0.6979)."""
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
    raise ValueError(f"unknown base model {name!r}")


def build_masks(schedule, L, n_tr, n_te, seed):
    """(train_mask, test_mask) over the observation axis. Time-only schedule.

    For random_uniform the second arg carries the retention PERCENT (10 ->
    keep 10% of observations i.i.d. Bernoulli), not a subsample interval."""
    if schedule == "random_uniform":
        prob = float(L) / 100.0
        mtr = sl.make_lab_schedule(n_tr, 0, "random_uniform", seed=seed, p=prob)
        mte = sl.make_lab_schedule(n_te, 0, "random_uniform", seed=seed + 1000, p=prob)
        return mtr, mte
    jf = 0.5 if schedule == "jittered" else 0.0
    mtr = sl.make_lab_schedule(n_tr, L, schedule, seed=seed, jitter_frac=jf)
    mte = sl.make_lab_schedule(n_te, L, schedule, seed=seed + 1000, jitter_frac=jf)
    return mtr, mte


def mean_gap_obs(mask):
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return float("nan")
    return float(np.mean(np.diff(idx)))


def _metrics(y_true, y_pred):
    return sl._metrics(y_true, y_pred)


def run(args):
    t0 = time.time()
    data = load_dow(identification=args.identification,
                    remove_y_spikes=not args.keep_spikes)
    Xtr, Xte = data["X_train"], data["X_val"]      # Dow has no test; val is the report set
    ytr, yte = data["y_train"], data["y_val"]
    ttr, tte = data["t_train"], data["t_val"]      # assay times, hours
    kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(yte)
    # Diagnostic only (never enters the manuscript): lag-1 persistence over the
    # validation assay series, i.e. copy the previous returned laboratory value.
    dense_ref_pers = r2_persistence(yte, ytr, 1)
    gap_te = np.diff(tte)
    gap_te = gap_te[gap_te < 400]                  # drop the campaign break
    print(f"[setup] DOW train={n_tr} val={n_te} assays  "
          f"val assay gap mean={gap_te.mean():.2f}h median={np.median(gap_te):.2f}h  "
          f"lag-1(assay) persistence R2={dense_ref_pers:.4f} [diagnostic]", flush=True)

    specs = []
    for s in args.schedules:
        if s == "random_uniform":
            specs += [(s, pct) for pct in args.retention_pcts]
        else:
            specs += [(s, L) for L in args.L_obs]
    D_steps = list(args.D_obs)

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
            for (schedule, L) in specs:
                cell_i += 1
                tag = f"{base}/seed{seed}/{schedule}/L{L}"
                mtr, mte = build_masks(schedule, L, n_tr, n_te, seed)
                tr_idx = np.flatnonzero(mtr)
                n_lab = len(tr_idx)
                L_eff = mean_gap_obs(mtr)                       # in ASSAYS
                te_idx = np.flatnonzero(mte)
                gap_h = np.diff(tte[te_idx]) if len(te_idx) > 1 else np.array([np.nan])
                gap_h = gap_h[gap_h < 400] if np.isfinite(gap_h).any() else gap_h
                gap_mean_h = float(np.nanmean(gap_h)) if len(gap_h) else float("nan")
                gap_med_h = float(np.nanmedian(gap_h)) if len(gap_h) else float("nan")

                cell_rows_needed = [
                    (base, seed, schedule, L, D, mode)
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
                        model = make_base(base, seed, kiv)
                        model.fit(Xtr[tr_idx], ytr[tr_idx])
                        yb_tr = np.asarray(model.predict(Xtr), dtype=float)
                        yb_te = np.asarray(model.predict(Xte), dtype=float)
                except Exception as e:  # noqa: BLE001
                    print(f"[FAIL {cell_i}/{n_cells}] {tag}: {type(e).__name__}: {e}", flush=True)
                    continue

                prior = float(ytr[tr_idx][-1])
                base_offline_r2 = float(_metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"])
                m_base_test = _metrics(yte, yb_te)            # full-axis, for the log line only

                # Corrector calibrated on OUT-OF-FOLD base residuals (rolling-origin),
                # not in-sample. Deployment yb_te unchanged -> static base unaffected.
                def _fp(X_tr, y_tr, X_te, _b=base, _s=seed, _k=kiv):
                    m = make_base(_b, _s, _k)
                    m.fit(X_tr, y_tr)
                    return m.predict(X_te)
                with np.errstate(all="ignore"):
                    y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)

                correctors = {}
                for mode in ALL_MODES:
                    c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
                    with np.errstate(all="ignore"):
                        c.fit(y_oof, yb_oof)
                    correctors[mode] = c

                rows = []
                for D in D_steps:
                    # Defensive: honest scoring; no-op at the canonical D>=1, drops
                    # self-scored steps only if this runner is ever invoked at D=0.
                    eval_mask = sl.honest_eval_mask(mte, D, n_te)
                    pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
                    m_pers = _metrics(yte[eval_mask], pers[eval_mask])
                    m_base_eval = _metrics(yte[eval_mask], yb_te[eval_mask])
                    for mode in ALL_MODES:
                        if (base, seed, schedule, L, D, mode) in done:
                            continue
                        with np.errstate(all="ignore"):
                            arrc = sl.sparse_arrc(yb_te, yte, mte, D, correctors[mode])
                        m_arrc = _metrics(yte[eval_mask], arrc[eval_mask])
                        rows.append({
                            "base_model": base, "seed": seed, "schedule": schedule,
                            "param": L, "D_steps": D, "mode": mode,
                            "L_eff_hours": round(L_eff, 3),   # in ASSAYS (name predates 2026-07-10)
                            "D_hours": round(float(D), 3),    # in ASSAYS
                            "assay_gap_mean_h": round(gap_mean_h, 3),
                            "assay_gap_median_h": round(gap_med_h, 3),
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
                            "dense_online_pers_r2": round(dense_ref_pers, 5),
                        })
                if rows:
                    df = pd.DataFrame(rows)
                    df.to_csv(out_path, mode="a", header=not header_written, index=False)
                    header_written = True
                    for r in rows:
                        done.add(tuple(r[c] for c in KEY_COLS))
                dt = time.time() - ct
                print(f"[ok {cell_i}/{n_cells}] {tag} n_lab={n_lab} L_eff={L_eff:.1f}obs "
                      f"base_test={m_base_test['r2']:.3f} +{len(rows)} rows ({dt:.1f}s)", flush=True)

    print(f"[done] total {time.time()-t0:.0f}s -> {out_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bases", nargs="+", default=["Ridge", "HistGBDT", "KSF-Net"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--L-obs", nargs="+", type=int, default=[1, 2, 3, 5, 8, 12, 20, 30])
    p.add_argument("--D-obs", nargs="+", type=int, default=[0, 1, 2, 3, 5, 8])
    p.add_argument("--retention-pcts", nargs="+", type=float,
                   default=[50, 30, 20, 10, 5, 3, 2, 1],
                   help="random_uniform: keep this PERCENT of observations")
    p.add_argument("--schedules", nargs="+", default=["regular", "jittered"])
    p.add_argument("--min-labels", type=int, default=60)
    p.add_argument("--keep-spikes", action="store_true",
                   help="retain the two suspect validation assays (17.2 / 34.0) "
                        "instead of the default exclusion; spike-sensitivity runs only")
    p.add_argument("--identification", default="certified",
                   choices=["certified", "legacy"],
                   help="assay identification: certified reconstruction (canonical) or the legacy |d2y| detector (bridge protocol, comparison only)")
    p.add_argument("--out", default="results/sparse_lab/dow_sparse_lab_sweep.csv")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    run(a)
