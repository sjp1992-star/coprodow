"""Record the hyper-parameters that the in-fit CV actually selects in the
canonical cells (FCC random_uniform 8 retentions x masks 42/52/62; Dow real
cadence, all 1585 training assays, seeds 42/52/62).

Only the FINAL fit of each cell is instrumented (the model whose predictions are
scored); the OOF-fold refits used to calibrate the corrector select their own
values on shorter histories and are not recorded here.

usage: python tools/hparams/selected_hparams.py <repository root> <out.csv> [--process fcc|dow|both]
       [--bases ...] [--retentions ...]
"""
import argparse, os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("out")
ap.add_argument("--process", default="both")
ap.add_argument("--bases", nargs="+",
                default=["Ridge", "Lasso", "ElasticNet", "Huber", "PLS", "HistGBDT", "KSF-Net"])
ap.add_argument("--retentions", nargs="+", type=float, default=[50, 30, 20, 10, 5, 3, 2, 1])
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))
os.chdir(os.path.abspath(a.repo))


def describe(base, model):
    """Pull the selected hyper-parameters out of a fitted wrapper."""
    m = getattr(model, "model_", model)
    d = {}
    if base == "Ridge":
        d["alpha"] = float(m.alpha_)
    elif base == "Lasso":
        d["alpha"] = float(m.alpha_)
        d["n_nonzero"] = int(np.sum(np.abs(m.coef_) > 0))
    elif base == "ElasticNet":
        d["alpha"] = float(m.alpha_); d["l1_ratio"] = float(m.l1_ratio_)
        d["n_nonzero"] = int(np.sum(np.abs(m.coef_) > 0))
    elif base == "Huber":
        d["epsilon"] = float(m.epsilon_); d["alpha"] = float(m.alpha_)
    elif base == "PLS":
        d["n_components"] = int(m.n_components_)
    elif base == "HistGBDT":
        d["early_stopping_active"] = bool(getattr(m, "do_early_stopping_", False))
        d["n_iter"] = int(m.n_iter_)
        d["max_iter"] = int(m.max_iter)
    elif base == "KSF-Net":
        k = m
        d["n_selected_features"] = int(len(getattr(k.selector_, "selected_indices_", []))) if k.selector_ is not None else -1
        reg = k.regressor_
        d["fusion_alpha"] = float(getattr(reg, "alpha_", np.nan)) if reg is not None else np.nan
        d["use_sfa"] = bool(k.use_sfa)
        fm = getattr(reg, "fast_model", None)
        if fm is not None and hasattr(fm, "n_iter_"):
            d["fast_histgbdt_n_iter"] = int(fm.n_iter_)
            d["fast_histgbdt_early_stopping"] = bool(getattr(fm, "do_early_stopping_", False))
    return d


rows = []
if a.process in ("fcc", "both"):
    import run_sparse_lab_sweep as fs
    from run_base_model_swap import load_fcc
    data = load_fcc()
    Xtr, ytr = data["X_train"], data["y_train"]; kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(data["y_test"])
    for base in a.bases:
        for pct in a.retentions:
            for seed in a.seeds:
                mtr, _ = fs.build_masks("random_uniform", pct, n_tr, n_te, seed)
                idx = np.flatnonzero(mtr)
                t0 = time.time()
                mdl = fs.make_base(base, seed, kiv)
                with np.errstate(all="ignore"):
                    mdl.fit(Xtr[idx], ytr[idx])
                d = describe(base, mdl)
                rows.append(dict(process="FCC", base=base, retention=pct, seed=seed,
                                 n_train=len(idx), seconds=round(time.time() - t0, 1),
                                 selected=json.dumps(d)))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
if a.process in ("dow", "both"):
    import run_sparse_lab_dow as ds
    from run_base_model_swap import load_dow
    data = load_dow()
    Xtr, ytr = data["X_train"], data["y_train"]; kiv = data["kiv_indices"]
    n_tr, n_te = len(ytr), len(data["y_val"])
    for base in a.bases:
        for seed in a.seeds:
            mtr, _ = ds.build_masks("regular", 1, n_tr, n_te, seed)
            idx = np.flatnonzero(mtr)
            t0 = time.time()
            mdl = ds.make_base(base, seed, kiv)
            with np.errstate(all="ignore"):
                mdl.fit(Xtr[idx], ytr[idx])
            d = describe(base, mdl)
            rows.append(dict(process="Dow", base=base, retention=100, seed=seed,
                             n_train=len(idx), seconds=round(time.time() - t0, 1),
                             selected=json.dumps(d)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
print("DONE", flush=True)
