"""Sparse-lab DEEP base models on DOW at REAL cadence -- torch-first, sklearn-free.

Mirrors run_sparse_lab_dow.py (same corrector / persistence / arrc logic, same CSV
schema so the outputs concatenate) but for the 5 deep models. Uses a numpy-only
Dow loader that EXACTLY reproduces data_loaders.load_dow_data +
prepare_dow_features (validated 2026-06-23: max abs diff 0.0, 7054x264 train /
2827x264 val, 44 base features). The 264-col lag-feature vector [t, t-1, ..., t-5]
is reordered to chronological [t-5, ..., t] and fed as seq_len=6, n_features=44.

y stays RAW (deep scale_y=True back-transforms) so corrector/persistence/metrics
match the classical Dow runner exactly. NO sklearn import (macOS torch-safety).
NO further masking of the already-sparse Dow data: real cadence = regular L=1
(every real-lab obs), causal D=1 (use previous returned lab). Early stopping uses
a HELD-OUT TAIL of the training labels (never the report val -> no leakage).

Run: env OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 python -u src/run_sparse_lab_dow_deep.py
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

import pandas as pd  # pandas does not pull in sklearn

ADJUST_SIGMA = 18.0
ALL_MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
KEY_COLS = ["base_model", "seed", "schedule", "param", "D_steps", "mode"]
DEEP_CLS = {"PatchTST": PatchTST, "iTransformer": iTransformer, "TSMixer": TSMixer,
            "Transformer": VanillaTransformer, "DLinear": DLinear,
            "LSTM": LSTM, "BiLSTM": BiLSTM, "GRU": GRU}
# Architecture/optimiser configs from results/fair_benchmark (FCC Optuna). These are
# architecture params (independent of n_features), reused as reasonable defaults; like
# the classical bases they are NOT Dow-tuned -- the study reports base vs base+ARRC and
# the model-agnostic spread-collapse, both robust to exact tuning.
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
    "LSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "BiLSTM": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
    "GRU": dict(hidden=128, num_layers=2, dropout=0.1, lr=0.001, batch_size=256),
}

# Fair tuning (2026-07-10): every deep/recurrent base is now Optuna-tuned ON DOW
# (src/tune_deep_dow.py, causal inner split = earlier 85% of the training labels
# vs their chronological 15% tail; the reporting split is never touched). The JSON
# is authoritative; the dict above is only the pre-2026-07-10 FCC-derived fallback.
# Reusing FCC configs on Dow badly handicapped these models (iTransformer picked
# lr=6.2e-3 on Dow versus the 1.41e-4 it inherited from FCC).
import json as _json
# DOW_DEEP_HPARAMS lets a re-baseline run point at a freshly tuned JSON without
# disturbing the canonical cache. The file at the canonical path was tuned on an
# earlier, superseded identification of the Dow assays and is not shipped, so absent
# the override the runner falls back to the documented FCC-derived configs.
_DOW_HP = os.environ.get("DOW_DEEP_HPARAMS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..",
    "results", "sparse_lab", "tuned", "dow_deep_hparams.json")
HP_SOURCE = "fcc-derived"
if os.path.exists(_DOW_HP):
    with open(_DOW_HP) as _f:
        for _m, _v in _json.load(_f).items():
            if _m in TUNED:
                TUNED[_m] = dict(_v["params"])
    HP_SOURCE = "dow-optuna:" + os.path.basename(_DOW_HP)
    print(f"[tuned] Dow-Optuna hparams loaded from {_DOW_HP} for {sorted(TUNED)}", flush=True)
else:
    print(f"[tuned] no Dow hparams at {_DOW_HP}; using FCC-derived architecture configs", flush=True)

# Revision (2026-11-28): the paper's protocol (Section 3.3) gives the recurrent nets the
# configurations selected by Optuna on dense FCC (results/sparse_lab/tuned/
# fcc_deep_hparams.json), exactly as run_sparse_lab_deep.py does; these are the
# configurations of Table 1's recurrent rows and the default (--recurrent-config
# fcc-optuna). --recurrent-config handpicked uses the hand-picked LSTM/BiLSTM/GRU
# defaults in TUNED above instead, as the runner of the first submission did.
# `apply_recurrent_config` is called from main().
_FCC_HP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "results", "sparse_lab", "tuned", "fcc_deep_hparams.json")
RECURRENT = ("LSTM", "BiLSTM", "GRU")


def apply_recurrent_config(choice: str) -> str:
    """Set TUNED for the recurrent nets; return a provenance label for the CSV."""
    if choice == "handpicked" or HP_SOURCE.startswith("dow-optuna"):
        return HP_SOURCE + ("+recurrent-handpicked" if choice == "handpicked" else "")
    with open(_FCC_HP) as f:
        hp = _json.load(f)
    for m in RECURRENT:
        TUNED[m] = dict(hp[m]["params"])
    print("[tuned] recurrent nets use the FCC-Optuna configs:",
          {m: TUNED[m] for m in RECURRENT}, flush=True)
    return HP_SOURCE + "+recurrent-fcc-optuna"


# Constant-gain OBL (Qin et al. 2021 deployed gains) on the same fitted base.
CONST_K = {"obl_constK_0.83": 0.83, "obl_constK_0.74": 0.74}
EVAL_MODES = ALL_MODES + list(CONST_K)
SAVE_PRED = ["ema_adaptive", "qin_obl", "obl_constK_0.83", "obl_constK_0.74", "naive"]

DOW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "data", "dow_data")
N_LAGS = 5
N_FEAT = 44
SEQ_LEN = N_LAGS + 1  # 6


def numpy_dow(n_lags=N_LAGS):
    """The canonical Dow loader, imported after torch is already loaded.

    This used to be a hand-rolled sklearn-free copy of `load_dow_data` +
    `prepare_dow_features`, carrying its own copy of the interpolation detector.
    `data_loaders` no longer imports sklearn at module scope, so the deep runners
    can call the real loader and there is exactly one definition of the Dow assay
    event set (2026-07-10).
    """
    from data_loaders import load_dow_data, prepare_dow_features
    tr, va = load_dow_data(remove_y_spikes=True, remove_interpolated_y=True)
    Xtr, Xva, ytr, yva, _ = prepare_dow_features(tr, va, n_lags=n_lags)
    assert Xtr.shape[1] == N_FEAT * (n_lags + 1), f"unexpected feature count {Xtr.shape[1]}"
    return Xtr, Xva, ytr, yva


def to_chrono(X, n_lags=N_LAGS, nf=N_FEAT):
    """Reorder feature blocks [t, t-1, ..., t-n] -> chronological [t-n, ..., t]
    so the deep nets see time in the natural direction. Returns (n, (n_lags+1)*nf)."""
    blocks = [X[:, i * nf:(i + 1) * nf] for i in range(n_lags + 1)]   # 0=t ... n=t-n
    return np.concatenate(blocks[::-1], axis=1)                       # t-n ... t


def zscore(Xtr, Xva):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    return ((Xtr - mu) / sd).astype(np.float32), ((Xva - mu) / sd).astype(np.float32)


def _metrics(yt, yp):
    return sl._metrics(yt, yp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bases", nargs="+",
                   default=["DLinear", "TSMixer", "PatchTST", "Transformer", "iTransformer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--out", default="results/sparse_lab/dow_real_cadence_deep.csv")
    p.add_argument("--recurrent-config", choices=["fcc-optuna", "handpicked"], default="fcc-optuna",
                   help="LSTM/BiLSTM/GRU configs: FCC-Optuna (paper protocol, default) "
                        "or the hand-picked defaults of the first submission's runner")
    p.add_argument("--cache", default=None,
                   help="directory for per-step deployed predictions (npz per cell)")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    hp_source = apply_recurrent_config(a.recurrent_config)

    t0 = time.time()
    Xtr_raw, Xva_raw, ytr, yva = numpy_dow()
    Xtr, Xva = zscore(to_chrono(Xtr_raw), to_chrono(Xva_raw))
    n_tr, n_te = len(ytr), len(yva)
    from persistence_baselines import r2_persistence  # sklearn-free
    dense_ref = r2_persistence(yva, ytr, 1)
    print(f"[setup] DOW deep train={n_tr} val={n_te} feats={N_FEAT}x{SEQ_LEN} "
          f"val lag-1 persistence R2={dense_ref:.4f} hparams={hp_source} "
          f"torch={torch.__version__} threads={torch.get_num_threads()}", flush=True)
    if a.cache:
        np.save(os.path.join(a.cache, "dow_yva.npy"), yva)

    # real cadence: every obs is a returned lab; causal previous lab => D=1
    mte = sl.make_lab_schedule(n_te, 1, "regular")     # all True
    D = 1
    tr_idx = np.arange(n_tr)                            # all training labels
    prior = float(ytr[tr_idx][-1])

    done = set()
    header = os.path.exists(a.out)
    if header:
        done = set(map(tuple, pd.read_csv(a.out)[KEY_COLS].values.tolist()))

    cells = [(b, s) for b in a.bases for s in a.seeds]
    for ci, (base, seed) in enumerate(cells, 1):
        if all((base, seed, "regular", 1, D, m) in done for m in EVAL_MODES):
            print(f"[skip {ci}/{len(cells)}] {base}/seed{seed} (done)", flush=True)
            continue
        ct = time.time()
        try:
            torch.manual_seed(seed)
            split = max(1, int(0.85 * n_tr))           # early-stop on a TRAIN tail (no val leakage)
            model = DEEP_CLS[base](seed=seed, max_epochs=a.epochs, patience=30,
                                   scale_y=True, **TUNED.get(base, {}))
            model.fit(Xtr[:split], ytr[:split], Xtr[split:], ytr[split:],
                      seq_len=SEQ_LEN, n_features=N_FEAT)
            yb_tr = np.asarray(model.predict(Xtr), dtype=float)
            yb_te = np.asarray(model.predict(Xva), dtype=float)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL {ci}/{len(cells)}] {base}/seed{seed}: {type(e).__name__}: {e}", flush=True)
            continue
        fit_s = time.time() - ct

        base_off = float(_metrics(ytr, yb_tr)["r2"])
        m_base = _metrics(yva, yb_te)
        # Calibrate the corrector on OUT-OF-FOLD base residuals. The deep base
        # was trained on Xtr[:split] with the tail Xtr[split:] held out for early
        # stopping, so its predictions on that tail are out-of-(gradient-)fit -- a
        # free single rolling-origin holdout, no extra training. Falls back to
        # in-sample only if the tail is too short.
        y_oof, yb_oof = ytr[split:], yb_tr[split:]
        if len(y_oof) < 5:
            y_oof, yb_oof = ytr, yb_tr
        correctors = {}
        with np.errstate(all="ignore"):
            for mode in ALL_MODES:
                c = RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=ADJUST_SIGMA)
                c.fit(y_oof, yb_oof)
                correctors[mode] = c
            for name, k in CONST_K.items():
                c = RecursiveResidualCorrector(mode="ema", ema_alpha=k, max_abs_adjust_sigma=ADJUST_SIGMA)
                c.fit(y_oof, yb_oof)
                correctors[name] = c

        pers = sl.sparse_persistence(yva, mte, D, prior_lab_value=prior)
        m_pers = _metrics(yva, pers)
        mse_p = float(np.mean((yva - pers) ** 2))
        preds = {"static": yb_te.astype(np.float32), "persistence": pers.astype(np.float32)}
        rows = []
        for mode in EVAL_MODES:
            with np.errstate(all="ignore"):
                arrc = sl.sparse_arrc(yb_te, yva, mte, D, correctors[mode])
            if mode in SAVE_PRED:
                preds[mode] = arrc.astype(np.float32)
            m_arrc = _metrics(yva, arrc)
            mse_a = float(np.mean((yva - arrc) ** 2))
            rows.append({
                "base_model": base, "seed": seed, "schedule": "regular", "param": 1,
                "D_steps": D, "mode": mode, "L_eff_obs": 1.0, "D_obs": D,
                "n_train_labels": n_tr,
                "ema_alpha": getattr(correctors[mode], "ema_alpha", np.nan),
                "base_offline_r2": round(base_off, 5),
                "base_test_r2": round(m_base["r2"], 5),
                "persistence_r2": round(m_pers["r2"], 5),
                "arrc_r2": round(m_arrc["r2"], 5),
                "arrc_minus_pers": round(m_arrc["r2"] - m_pers["r2"], 5),
                "base_minus_pers": round(m_base["r2"] - m_pers["r2"], 5),
                # provenance columns
                "arrc_rmse": round(m_arrc["rmse"], 5), "persistence_rmse": round(m_pers["rmse"], 5),
                "skill_vs_pers": round(1.0 - mse_a / mse_p, 5) if mse_p > 0 else np.nan,
                "n_eval": int(len(yva)), "n_oof": int(len(y_oof)), "hparam_source": hp_source,
                "fit_seconds": round(fit_s, 1), "torch_version": torch.__version__,
            })
        if a.cache:
            np.savez_compressed(os.path.join(a.cache, f"dow_{base}_{seed}_regular_1_D{D}.npz"),
                                mte=mte, oof_resid=(y_oof - yb_oof).astype(np.float32),
                                prior=prior, **preds)
        pd.DataFrame(rows).to_csv(a.out, mode="a", header=not header, index=False)
        header = True
        for r in rows:
            done.add(tuple(r[c] for c in KEY_COLS))
        print(f"[ok {ci}/{len(cells)}] {base}/seed{seed} base_test={m_base['r2']:.3f} "
              f"arrc(ema_adaptive ~)={_metrics(yva, sl.sparse_arrc(yb_te,yva,mte,D,correctors['ema_adaptive']))['r2']:.3f} "
              f"({time.time()-ct:.0f}s)", flush=True)

    print(f"[done] total {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
