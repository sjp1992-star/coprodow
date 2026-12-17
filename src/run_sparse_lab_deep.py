"""Sparse-lab sweep for the MULTIVARIATE DEEP base models (PatchTST /
iTransformer / TSMixer).

SEPARATE from run_sparse_lab_sweep.py because of a documented macOS failure:
importing scikit-learn before PyTorch training corrupts torch memory (see
modern_models/base.py). This file
therefore imports torch FIRST and NEVER imports sklearn / data_loaders /
run_base_model_swap. FCC is loaded + windowed + z-scored with plain numpy
(replicating load_fcc_data). sparse_lab / arrc / persistence_baselines are
sklearn-free and safe to import.

Each FCC row is a complete (seq_len=10, n_features=15) window; the deep net
regresses each window -> y_t independently, using ALL 15 process variables
(multivariate, target excluded). Sparse-row training is therefore sound (no
KSF-style temporal-adjacency requirement); only label count is affected.

Output schema matches fcc_sparse_lab_sweep.csv so analyze_sparse_lab.py can
concatenate the two. Per-cell CSV checkpoint (resumable).

Run: env OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 python -u src/run_sparse_lab_deep.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch  # noqa: F401  (import torch before anything sklearn-adjacent)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modern_models.patchtst import PatchTST
from modern_models.itransformer import iTransformer
from modern_models.tsmixer import TSMixer
from modern_models.vanilla_transformer import VanillaTransformer
from modern_models.dlinear import DLinear
from modern_models.lstm import LSTM, BiLSTM, GRU

import sparse_lab as sl
from arrc import RecursiveResidualCorrector
from oof_residuals import oof_base_residuals  # numpy-only, sklearn-free

import pandas as pd  # pandas does not pull in sklearn

TAU = 0.05
ADJUST_SIGMA = 18.0
ALL_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
DEEP_CLS = {"PatchTST": PatchTST, "iTransformer": iTransformer, "TSMixer": TSMixer,
            "Transformer": VanillaTransformer, "DLinear": DLinear,
            "LSTM": LSTM, "BiLSTM": BiLSTM, "GRU": GRU}

# Tuned hyperparameters from results/fair_benchmark (Optuna, FCC seed 42 best_params):
# the architecture+optimiser config that reached ~0.5-0.58 test R2 on dense FCC
# (matching/exceeding the benchmark's best Transformer 0.54). Using these instead of
# fixed defaults, which understate the deep bases.
TUNED = {
    "PatchTST": dict(patch_len=2, stride=2, d_model=32, nhead=2, num_layers=1,
                     d_ff=128, dropout=0.291, lr=0.00437, batch_size=128),
    "iTransformer": dict(d_model=128, nhead=2, num_layers=2, d_ff=128,
                         dropout=0.296, lr=0.000141, batch_size=512),
    "TSMixer": dict(n_blocks=4, hidden_time=128, hidden_feat=128,
                    dropout=0.162, lr=0.000748, batch_size=512),
    "Transformer": dict(d_model=128, nhead=2, num_layers=1, d_ff=64,
                        dropout=0.149, lr=0.00102, batch_size=256),
    "DLinear": dict(kernel_size=7, lr=0.00102, batch_size=256),
    # Recurrent bases (added 2026-07-09): standard, fair configurations (not
    # handicapped) so the recurrent architectures of the Dow literature get a
    # like-for-like test alongside the other deep models.
    "LSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "BiLSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "GRU": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
}

# Fair tuning (2026-07-10): the 5 deep bases above already carry FCC-Optuna configs;
# the 3 recurrent bases were hand-picked defaults, so they are now Optuna-tuned on
# FCC too (src/tune_deep_fcc.py, held-out val split, test never touched).
import json as _json
_FCC_HP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "results", "sparse_lab", "tuned", "fcc_deep_hparams.json")
if os.path.exists(_FCC_HP):
    with open(_FCC_HP) as _f:
        for _m, _v in _json.load(_f).items():
            if _m in ("LSTM", "BiLSTM", "GRU"):
                TUNED[_m] = dict(_v["params"])
    print("[tuned] FCC-Optuna hparams loaded for LSTM/BiLSTM/GRU", flush=True)
KEY_COLS = ["base_model", "seed", "schedule", "param", "D_steps", "mode"]

# Revision (2026-11-28) ----------------------------------------------------------
# (1) Early stopping. With --val-labels masked (the default) the networks early-stop
#     on the validation labels that survive the SAME schedule as training and test,
#     drawn with an independent seed (train s, test s+1000, val s+2000), so the base
#     model sees only surviving labels at every retention level. --val-labels dense
#     early-stops on all 10,399 validation labels instead, the setting of the first
#     submission.
# (2) Constant-gain OBL as deployed by Qin et al. (2021) is evaluated on the same
#     fitted base as the canonical modes: mode "ema" with the gain fixed, same
#     OOF-fitted r0 and 18-sigma clip as the canonical "ema".
# (3) --cache DIR stores the per-step deployed predictions of the key rules, for the
#     paired / time-block analyses.
CONST_K = {"obl_constK_0.83": 0.83, "obl_constK_0.74": 0.74}
EVAL_MODES = ALL_MODES + list(CONST_K)
SAVE_PRED = ["ema_adaptive", "qin_obl", "obl_constK_0.83", "obl_constK_0.74", "naive"]
VAL_SEED_OFFSET = 2000

FCC_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "..", "data", "copro_data", "fcc_normalized_data.csv")
if os.environ.get("SOFTSENSOR_FCC_CSV") or not os.path.exists(FCC_CSV):  # release: found as the other runners find it
    from data_loaders import FCC_CSV_CANDIDATES
    FCC_CSV = str(next((p for p in FCC_CSV_CANDIDATES if p.exists()), FCC_CSV))

DOW_GAP_HOURS = np.array(
    [1] * 715 + [2] * 142 + [3] * 52 + [4] * 30 + [5] * 20
    + [6] * 11 + [8] * 8 + [10] * 5 + [12] * 5 + [18] * 3 + [24] * 4 + [35] * 1
)


def load_fcc_numpy(window=10, split=(0.8, 0.1, 0.1)):
    """Replicate load_fcc_data with numpy only (no sklearn StandardScaler)."""
    df = pd.read_csv(FCC_CSV)
    target = "Target"
    feats = [c for c in df.columns if c != target]
    Xr = df[feats].values.astype(np.float64)
    yr = df[target].values.astype(np.float64)
    n = len(Xr) - window + 1
    nf = Xr.shape[1]
    Xseq = np.zeros((n, window * nf))
    for i in range(n):
        Xseq[i] = Xr[i:i + window].ravel()
    yseq = yr[window - 1:]
    ntr = int(n * split[0]); nv = int(n * split[1])
    Xtr, Xva, Xte = Xseq[:ntr], Xseq[ntr:ntr + nv], Xseq[ntr + nv:]
    ytr, yva, yte = yseq[:ntr], yseq[ntr:ntr + nv], yseq[ntr + nv:]
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd; Xte = (Xte - mu) / sd
    muy, sdy = ytr.mean(), (ytr.std() or 1.0)
    ytr = (ytr - muy) / sdy; yva = (yva - muy) / sdy; yte = (yte - muy) / sdy
    return (Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32),
            ytr, yva, yte)


def fit_deep(name, X, y, seed, epochs, Xval, yval, seq_len=10, n_features=15):
    """Fit a deep base model on (X, y) with early stopping on a PROPER held-out
    validation set (Xval, yval), matching the fair_benchmark training procedure
    (patience 30). Using a real val set + adequate patience is what reproduces
    the benchmark's deep-model performance; a train-tail val + small patience
    under-trains them."""
    cls = DEEP_CLS[name]
    model = cls(seed=seed, max_epochs=epochs, patience=30, scale_y=False, **TUNED.get(name, {}))
    model.fit(X, y, Xval, yval, seq_len=seq_len, n_features=n_features)
    return model


def build_masks(schedule, param, n_tr, n_te, seed):
    if schedule in ("regular", "jittered"):
        L = int(param); jf = 0.5 if schedule == "jittered" else 0.0
        mtr = sl.make_lab_schedule(n_tr, L, schedule, seed=seed, jitter_frac=jf)
        mte = sl.make_lab_schedule(n_te, L, schedule, seed=seed + 1000, jitter_frac=jf)
    elif schedule == "random_uniform":
        prob = float(param) / 100.0          # param is retention PERCENT
        mtr = sl.make_lab_schedule(n_tr, 0, "random_uniform", seed=seed, p=prob)
        mte = sl.make_lab_schedule(n_te, 0, "random_uniform", seed=seed + 1000, p=prob)
    else:
        m = int(param)
        iv = np.maximum(1, (DOW_GAP_HOURS * 6 * m).astype(int))
        mtr = sl.make_lab_schedule(n_tr, 0, "dow_matched", seed=seed, dow_intervals=iv)
        mte = sl.make_lab_schedule(n_te, 0, "dow_matched", seed=seed + 1000, dow_intervals=iv)
    return mtr, mte


def build_val_mask(schedule, param, n_va, seed):
    """Validation labels that survive the same feedback schedule as training/test.

    Same generator and parameters as `build_masks`, independent seed s + 2000, so the
    early-stopping set has the label density the deployed model would really have.
    Time-only, never sees y (the sparse_lab anti-selection invariant)."""
    s = seed + VAL_SEED_OFFSET
    if schedule in ("regular", "jittered"):
        L = int(param); jf = 0.5 if schedule == "jittered" else 0.0
        return sl.make_lab_schedule(n_va, L, schedule, seed=s, jitter_frac=jf)
    if schedule == "random_uniform":
        return sl.make_lab_schedule(n_va, 0, "random_uniform", seed=s, p=float(param) / 100.0)
    m = int(param)
    iv = np.maximum(1, (DOW_GAP_HOURS * 6 * m).astype(int))
    return sl.make_lab_schedule(n_va, 0, "dow_matched", seed=s, dow_intervals=iv)


def mean_gap_hours(mask):
    idx = np.flatnonzero(mask)
    return float(np.mean(np.diff(idx))) / 6.0 if len(idx) >= 2 else float("nan")


def specs(L_steps, dow_scales, schedules, retention_pcts=None):
    out = []
    if "regular" in schedules:
        out += [("regular", L) for L in L_steps]
    if "jittered" in schedules:
        out += [("jittered", L) for L in L_steps]
    if "dow_matched" in schedules:
        out += [("dow_matched", m) for m in dow_scales]
    if "random_uniform" in schedules:
        out += [("random_uniform", pct) for pct in (retention_pcts or [])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bases", nargs="+", default=["DLinear", "TSMixer", "PatchTST", "Transformer", "iTransformer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--L-hours", nargs="+", type=float, default=[0.5, 1, 2, 4, 8, 12, 24, 48])
    p.add_argument("--D-hours", nargs="+", type=float, default=[0, 1, 3, 6, 12])
    p.add_argument("--dow-scales", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--retention-pcts", nargs="+", type=float,
                   default=[50, 30, 20, 10, 5, 3, 2, 1],
                   help="random_uniform: per-step lab retention in PERCENT")
    p.add_argument("--schedules", nargs="+", default=["regular", "jittered", "dow_matched"])
    p.add_argument("--min-labels", type=int, default=120)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--out", default="results/sparse_lab/fcc_sparse_lab_deep.csv")
    p.add_argument("--val-labels", choices=["masked", "dense"], default="masked",
                   help="early-stopping labels: 'masked' = validation labels surviving the "
                        "same schedule (default); 'dense' = all validation labels "
                        "(as in the first submission)")
    p.add_argument("--min-val-labels", type=int, default=20)
    p.add_argument("--cache", default=None,
                   help="directory for per-step deployed predictions (npz per cell)")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)

    t0 = time.time()
    Xtr, Xva, Xte, ytr, yva, yte = load_fcc_numpy()
    n_tr, n_va, n_te = len(ytr), len(yva), len(yte)
    from persistence_baselines import r2_persistence
    dense = r2_persistence(yte, ytr, 1)
    print(f"[setup] FCC train={n_tr} val={n_va} test={n_te} dense-online persistence={dense:.4f} "
          f"val_labels={a.val_labels} torch={torch.__version__} threads={torch.get_num_threads()}",
          flush=True)
    if a.cache:
        np.save(os.path.join(a.cache, "fcc_yte.npy"), yte)

    L_steps = [int(round(h * 6)) for h in a.L_hours]
    D_steps = [int(round(h * 6)) for h in a.D_hours]
    sp = specs(L_steps, a.dow_scales, a.schedules, a.retention_pcts)

    done = set()
    header = os.path.exists(a.out)
    if header:
        done = set(map(tuple, pd.read_csv(a.out)[KEY_COLS].values.tolist()))
        print(f"[resume] {len(done)} rows present", flush=True)

    cells = [(b, s, sc, pm) for b in a.bases for s in a.seeds for (sc, pm) in sp]
    for ci, (base, seed, schedule, param) in enumerate(cells, 1):
        tag = f"{base}/seed{seed}/{schedule}/{param}"
        mtr, mte = build_masks(schedule, param, n_tr, n_te, seed)
        tr_idx = np.flatnonzero(mtr); n_lab = len(tr_idx)
        if all((base, seed, schedule, param, D, m) in done for D in D_steps for m in EVAL_MODES):
            print(f"[skip {ci}/{len(cells)}] {tag} done", flush=True); continue
        if n_lab < a.min_labels:
            print(f"[skip {ci}/{len(cells)}] {tag} n_lab={n_lab}<min", flush=True); continue
        # Early-stopping labels: only validation labels that survive the same
        # schedule, unless --val-labels dense (the first submission's setting).
        if a.val_labels == "masked":
            mva = build_val_mask(schedule, param, n_va, seed)
        else:
            mva = np.ones(n_va, dtype=bool)
        va_idx = np.flatnonzero(mva); n_val = len(va_idx)
        if n_val < a.min_val_labels:
            print(f"[skip {ci}/{len(cells)}] {tag} n_val={n_val}<min", flush=True); continue
        Xva_es, yva_es = Xva[va_idx], yva[va_idx]
        ct = time.time()
        try:
            model = fit_deep(base, Xtr[tr_idx], ytr[tr_idx], seed, a.epochs, Xva_es, yva_es)
            yb_tr = np.asarray(model.predict(Xtr), float)
            yb_te = np.asarray(model.predict(Xte), float)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True); continue
        fit_s = time.time() - ct
        prior = float(ytr[tr_idx][-1])
        base_off = float(sl._metrics(ytr[tr_idx], yb_tr[tr_idx])["r2"])
        mbt = sl._metrics(yte, yb_te)                       # full-axis, for the log line only

        # Calibrate the corrector on OUT-OF-FOLD base residuals via a single
        # expanding-window holdout (one extra deep fit; K-fold avoided to keep the
        # deep cost ~2x not Kx). Deployment predictions yb_te are unchanged.
        # The holdout fit early-stops on the same masked validation labels.
        def _fp_deep(X_tr, y_tr, X_te, _b=base, _s=seed, _e=a.epochs, _xv=Xva_es, _yv=yva_es):
            return fit_deep(_b, X_tr, y_tr, _s, _e, _xv, _yv).predict(X_te)
        oof_fallback = False
        try:
            with np.errstate(all="ignore"):
                y_oof, yb_oof = oof_base_residuals(_fp_deep, Xtr[tr_idx], ytr[tr_idx], n_splits=1)
        except Exception as e:  # noqa: BLE001  OOF fit failed -> in-sample fallback
            print(f"[oof-fallback {ci}/{len(cells)}] {tag}: {type(e).__name__}: {e}", flush=True)
            y_oof, yb_oof = ytr[tr_idx], yb_tr[tr_idx]
            oof_fallback = True

        correctors = {}
        with np.errstate(all="ignore"):
            for mode in ALL_MODES:
                c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
                c.fit(y_oof, yb_oof); correctors[mode] = c
            for name, k in CONST_K.items():
                c = RecursiveResidualCorrector(mode="ema", ema_alpha=k, max_abs_adjust_sigma=ADJUST_SIGMA)
                c.fit(y_oof, yb_oof); correctors[name] = c
        rows = []
        L_eff = mean_gap_hours(mtr)
        for D in D_steps:
            eval_mask = sl.honest_eval_mask(mte, D, n_te)   # drop self-scored (D=0)
            pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
            mp = sl._metrics(yte[eval_mask], pers[eval_mask])
            mbe = sl._metrics(yte[eval_mask], yb_te[eval_mask])
            mse_p = float(np.mean((yte[eval_mask] - pers[eval_mask]) ** 2))
            preds = {"static": yb_te.astype(np.float32), "persistence": pers.astype(np.float32)}
            for mode in EVAL_MODES:
                with np.errstate(all="ignore"):
                    arrc = sl.sparse_arrc(yb_te, yte, mte, D, correctors[mode])
                if mode in SAVE_PRED:
                    preds[mode] = arrc.astype(np.float32)
                if (base, seed, schedule, param, D, mode) in done:
                    continue
                ma = sl._metrics(yte[eval_mask], arrc[eval_mask])
                mse_a = float(np.mean((yte[eval_mask] - arrc[eval_mask]) ** 2))
                rows.append({
                    "base_model": base, "seed": seed, "schedule": schedule, "param": param,
                    "D_steps": D, "mode": mode, "L_eff_hours": round(L_eff, 3),
                    "D_hours": round(D / 6.0, 3), "n_train_labels": n_lab,
                    "n_eval": int(eval_mask.sum()),
                    "ema_alpha": getattr(correctors[mode], "ema_alpha", np.nan),
                    "base_offline_r2": round(base_off, 5), "base_test_r2": round(mbe["r2"], 5),
                    "persistence_r2": round(mp["r2"], 5), "arrc_r2": round(ma["r2"], 5),
                    "arrc_minus_pers": round(ma["r2"] - mp["r2"], 5),
                    "base_minus_pers": round(mbe["r2"] - mp["r2"], 5),
                    "arrc_rmse": round(ma["rmse"], 5), "persistence_rmse": round(mp["rmse"], 5),
                    "dense_online_pers_r2": round(dense, 5),
                    # provenance columns
                    "skill_vs_pers": round(1.0 - mse_a / mse_p, 5) if mse_p > 0 else np.nan,
                    "val_labels": a.val_labels, "n_val_labels": n_val,
                    "n_oof": int(len(y_oof)), "oof_fallback": oof_fallback,
                    "fit_seconds": round(fit_s, 1), "torch_version": torch.__version__,
                })
            if a.cache:
                np.savez_compressed(
                    os.path.join(a.cache, f"fcc_{base}_{seed}_{schedule}_{param:g}_D{D}.npz"),
                    mtr=mtr, mte=mte, mva=mva, eval_mask=eval_mask,
                    oof_resid=(np.asarray(y_oof) - np.asarray(yb_oof)).astype(np.float32),
                    prior=prior, **preds)
        if rows:
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not header, index=False)
            header = True
            for r in rows:
                done.add(tuple(r[c] for c in KEY_COLS))
        _emaA = sl._metrics(yte[eval_mask], sl.sparse_arrc(yb_te, yte, mte, D, correctors["ema_adaptive"])[eval_mask])["r2"]
        print(f"[ok {ci}/{len(cells)}] {tag} n_lab={n_lab} n_val={n_val} base_test={mbt['r2']:.3f} "
              f"emaA={_emaA:.4f}(a={correctors['ema_adaptive'].ema_alpha:.2f}) "
              f"+{len(rows)}r fit={fit_s:.0f}s ({time.time()-ct:.0f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
