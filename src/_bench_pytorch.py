#!/usr/bin/env python3
"""
Phase A: PyTorch models + Optuna hyperparameter tuning.
Must run in a CLEAN process — NO sklearn imports allowed.

Usage:
    TORCHDYNAMO_DISABLE=1 python _bench_pytorch.py --dataset dow --seed 42 --n-trials 20
"""

import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn

optuna.logging.set_verbosity(optuna.logging.WARNING)

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

RESULTS_DIR = SRC_DIR.parent / "results" / "fair_benchmark"
NPZ_DIR = SRC_DIR.parent / "results" / "modern_benchmark"

# ── Pure numpy metrics (no sklearn) ─────────────────────────────

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# ── Data loading ────────────────────────────────────────────────

def load_data(dataset):
    npz = np.load(NPZ_DIR / f"{dataset}_prepared.npz")
    if dataset == "dow":
        return dict(
            X_train=npz["X_train"].astype(np.float32),
            X_val=npz["X_val"].astype(np.float32),
            y_train=npz["y_train"].astype(np.float32),
            y_val=npz["y_val"].astype(np.float32),
            X_test=None, y_test=None,
            n_features=44, seq_len=6, scale_y=True,
        )
    else:
        return dict(
            X_train=npz["X_train"].astype(np.float32),
            X_val=npz["X_val"].astype(np.float32),
            X_test=npz["X_test"].astype(np.float32),
            y_train=npz["y_train"].astype(np.float32),
            y_val=npz["y_val"].astype(np.float32),
            y_test=npz["y_test"].astype(np.float32),
            n_features=15, seq_len=10, scale_y=False,
        )

# ── SimpleScaler (no sklearn) ──────────────────────────────────

class SimpleScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0).astype(np.float32)
        self.std_ = X.std(axis=0).astype(np.float32)
        self.std_[self.std_ < 1e-12] = 1.0
        return self
    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)
    def fit_transform(self, X):
        return self.fit(X).transform(X)
    def inverse_transform(self, X):
        return (X * self.std_ + self.mean_).astype(np.float32)

# ── Training engine ─────────────────────────────────────────────

def train_and_evaluate(model, data, lr, batch_size, max_epochs=300,
                       patience=30, seed=42):
    """Train a PyTorch model, return val R² and predictions."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    nf, sl = data["n_features"], data["seq_len"]

    # Scale X (fit on train)
    xs = SimpleScaler()
    X_tr = xs.fit_transform(data["X_train"]).reshape(-1, sl, nf)
    X_va = xs.transform(data["X_val"]).reshape(-1, sl, nf)

    # Scale y if needed
    if data["scale_y"]:
        ys = SimpleScaler()
        y_tr = ys.fit_transform(data["y_train"].reshape(-1, 1)).ravel()
        y_va = ys.transform(data["y_val"].reshape(-1, 1)).ravel()
    else:
        ys = None
        y_tr = data["y_train"].copy()
        y_va = data["y_val"].copy()

    X_t = torch.from_numpy(X_tr.copy())
    y_t = torch.from_numpy(y_tr.copy()).unsqueeze(1)
    Xv_t = torch.from_numpy(X_va.copy())
    yv_t = torch.from_numpy(y_va.copy()).unsqueeze(1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    crit = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    n_samples = len(X_t)

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = crit(model(X_t[idx]), y_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv_t), yv_t).item()

        if vl < best_val_loss - 1e-6:
            best_val_loss = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    # Evaluate
    with torch.no_grad():
        pred_va = model(Xv_t).numpy().ravel()
    if ys:
        pred_va = ys.inverse_transform(pred_va.reshape(-1, 1)).ravel()
        y_val_orig = data["y_val"]
    else:
        y_val_orig = data["y_val"]

    val_r2 = r2_score(y_val_orig, pred_va)

    # Test set (FCC only)
    test_r2 = None
    if data["X_test"] is not None:
        X_te = xs.transform(data["X_test"]).reshape(-1, sl, nf)
        Xte_t = torch.from_numpy(X_te.copy())
        with torch.no_grad():
            pred_te = model(Xte_t).numpy().ravel()
        if ys:
            pred_te = ys.inverse_transform(pred_te.reshape(-1, 1)).ravel()
        test_r2 = r2_score(data["y_test"], pred_te)

    return val_r2, test_r2, ep + 1, best_val_loss

# ── Model builders with Optuna search spaces ───────────────────

def build_dlinear(trial, nf, sl):
    from modern_models.dlinear import DLinearModel
    kernel = trial.suggest_categorical("kernel_size", [3, 5, 7])
    return DLinearModel(sl, nf, kernel)

def build_patchtst(trial, nf, sl):
    from modern_models.patchtst import PatchTSTModel
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead = trial.suggest_categorical("nhead", [2, 4])
    if d_model % nhead != 0:
        nhead = 2
    return PatchTSTModel(
        sl, nf,
        patch_len=trial.suggest_categorical("patch_len", [2, 4]),
        stride=trial.suggest_int("stride", 1, 2),
        d_model=d_model, nhead=nhead,
        num_layers=trial.suggest_int("num_layers", 1, 3),
        d_ff=trial.suggest_categorical("d_ff", [64, 128, 256]),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
    )

def build_mamba(trial, nf, sl):
    from modern_models.mamba_proper import MambaModel
    return MambaModel(
        nf, sl,
        d_model=trial.suggest_categorical("d_model", [32, 64]),
        d_state=trial.suggest_categorical("d_state", [8, 16]),
        n_layers=trial.suggest_int("n_layers", 1, 2),
        d_conv=trial.suggest_categorical("d_conv", [3, 4]),
        expand=trial.suggest_int("expand", 1, 2),
        dropout=trial.suggest_float("dropout", 0.0, 0.2),
    )

def build_itransformer(trial, nf, sl):
    from modern_models.itransformer import iTransformerModel
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead = trial.suggest_categorical("nhead", [2, 4])
    if d_model % nhead != 0:
        nhead = 2
    return iTransformerModel(
        sl, nf, d_model=d_model, nhead=nhead,
        num_layers=trial.suggest_int("num_layers", 1, 3),
        d_ff=trial.suggest_categorical("d_ff", [64, 128, 256]),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
    )

def build_tsmixer(trial, nf, sl):
    from modern_models.tsmixer import TSMixerModel
    hidden = trial.suggest_categorical("hidden", [32, 64, 128])
    return TSMixerModel(
        sl, nf,
        n_blocks=trial.suggest_int("n_blocks", 2, 4),
        hidden_time=hidden, hidden_feat=hidden,
        dropout=trial.suggest_float("dropout", 0.0, 0.2),
    )

def build_timesnet(trial, nf, sl):
    from modern_models.timesnet import TimesNetModel
    return TimesNetModel(
        sl, nf,
        d_model=trial.suggest_categorical("d_model", [32, 64]),
        d_ff=trial.suggest_categorical("d_ff", [16, 32]),
        n_layers=trial.suggest_int("n_layers", 1, 2),
        top_k=trial.suggest_int("top_k", 2, 3),
        dropout=trial.suggest_float("dropout", 0.0, 0.2),
    )

def build_lstm(trial, nf, sl):
    hidden = trial.suggest_categorical("hidden", [32, 64, 128])
    rnn = nn.LSTM(nf, hidden, batch_first=True)
    fc = nn.Linear(hidden, 1)
    class LSTMModel(nn.Module):
        def __init__(self, rnn, fc):
            super().__init__()
            self.rnn = rnn; self.fc = fc
        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])
    return LSTMModel(rnn, fc)

def build_gru(trial, nf, sl):
    hidden = trial.suggest_categorical("hidden", [32, 64, 128])
    rnn = nn.GRU(nf, hidden, batch_first=True)
    fc = nn.Linear(hidden, 1)
    class GRUModel(nn.Module):
        def __init__(self, rnn, fc):
            super().__init__()
            self.rnn = rnn; self.fc = fc
        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])
    return GRUModel(rnn, fc)

def build_transformer(trial, nf, sl):
    import math
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead = trial.suggest_categorical("nhead", [2, 4])
    if d_model % nhead != 0:
        nhead = 2
    num_layers = trial.suggest_int("num_layers", 1, 3)
    d_ff = trial.suggest_categorical("d_ff", [64, 128, 256])
    dropout = trial.suggest_float("dropout", 0.0, 0.3)

    class TransModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(nf, d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_ff, dropout, batch_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(enc_layer, num_layers)
            self.head = nn.Linear(d_model, 1)
            # Positional encoding
            pe = torch.zeros(1, 500, d_model)
            pos = torch.arange(500).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
            pe[0, :, 0::2] = torch.sin(pos * div)
            pe[0, :, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe)
        def forward(self, x):
            h = self.proj(x) + self.pe[:, :x.size(1), :]
            return self.head(self.enc(h)[:, -1, :])
    return TransModel()

# Model registry
MODEL_BUILDERS = {
    "DLinear": build_dlinear,
    "PatchTST": build_patchtst,
    "Mamba": build_mamba,
    "iTransformer": build_itransformer,
    "TSMixer": build_tsmixer,
    "TimesNet": build_timesnet,
    "LSTM": build_lstm,
    "GRU": build_gru,
    "Transformer": build_transformer,
}

# ── Main benchmark loop ────────────────────────────────────────

def run_model(model_name, data, n_trials, seed):
    """Run Optuna tuning for one model, return best result."""
    nf, sl = data["n_features"], data["seq_len"]
    builder = MODEL_BUILDERS[model_name]

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])
        torch.manual_seed(seed)
        model = builder(trial, nf, sl)
        n_params = sum(p.numel() for p in model.parameters())
        trial.set_user_attr("n_params", n_params)

        val_r2, _, epochs, val_loss = train_and_evaluate(
            model, data, lr, batch_size, max_epochs=300, patience=30, seed=seed
        )
        trial.set_user_attr("val_r2", val_r2)
        trial.set_user_attr("epochs_trained", epochs)
        return val_loss  # minimize

    study = optuna.create_study(direction="minimize",
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tune_time = time.time() - t0

    best = study.best_trial
    best_params = best.params

    # Retrain with best params and evaluate
    torch.manual_seed(seed)
    # Rebuild model with best params
    class _FakeTrial:
        """Replay best params as if they were suggested by Optuna."""
        def __init__(self, params):
            self._params = params
        def suggest_float(self, name, *a, **kw):
            return self._params[name]
        def suggest_int(self, name, *a, **kw):
            return self._params[name]
        def suggest_categorical(self, name, *a, **kw):
            return self._params[name]

    fake = _FakeTrial(best_params)
    model = builder(fake, nf, sl)
    n_params = sum(p.numel() for p in model.parameters())

    val_r2, test_r2, epochs, _ = train_and_evaluate(
        model, data,
        lr=best_params["lr"],
        batch_size=best_params["batch_size"],
        max_epochs=300, patience=30, seed=seed,
    )

    return {
        "model": model_name,
        "seed": seed,
        "val_r2": val_r2,
        "test_r2": test_r2,
        "n_params": n_params,
        "epochs_trained": epochs,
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
    print(f" PyTorch Benchmark: {args.dataset.upper()}", flush=True)
    print(f" Seed={args.seed}, Trials={args.n_trials}", flush=True)
    print(f"{'='*60}\n", flush=True)

    data = load_data(args.dataset)
    print(f"Data: X_train={data['X_train'].shape}, scale_y={data['scale_y']}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models = args.models or list(MODEL_BUILDERS.keys())
    results = []

    for name in models:
        if name not in MODEL_BUILDERS:
            print(f"  {name}: UNKNOWN, skipping", flush=True)
            continue
        print(f"\n  {name} ({args.n_trials} trials)...", flush=True)
        try:
            result = run_model(name, data, args.n_trials, args.seed)
            results.append(result)
            print(f"    val R²={result['val_r2']:.4f}  "
                  f"test R²={result['test_r2']}"
                  f"  params={result['n_params']}  "
                  f"epochs={result['epochs_trained']}  "
                  f"tune={result['tune_time_s']:.0f}s", flush=True)
            print(f"    best: {result['best_params']}", flush=True)
        except Exception as e:
            print(f"    FAILED: {e}", flush=True)
            import traceback; traceback.print_exc()
            results.append({
                "model": name, "seed": args.seed,
                "val_r2": np.nan, "test_r2": np.nan,
                "n_params": 0, "epochs_trained": 0,
                "tune_time_s": 0, "best_params": "{}",
                "n_trials": args.n_trials, "error": str(e),
            })

    # Save
    import pandas as pd
    df = pd.DataFrame(results)
    out = RESULTS_DIR / f"pytorch_{args.dataset}_seed{args.seed}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}", flush=True)

    # Summary
    print(f"\n{'='*60}", flush=True)
    print(f" RESULTS: {args.dataset.upper()} seed={args.seed}", flush=True)
    print(f"{'='*60}", flush=True)
    for r in sorted(results, key=lambda x: -(x.get("val_r2") or -999)):
        print(f"  {r['model']:15s}  val R²={r.get('val_r2', np.nan):.4f}  "
              f"test R²={r.get('test_r2', 'N/A')}  "
              f"params={r.get('n_params', 0)}", flush=True)


if __name__ == "__main__":
    main()
