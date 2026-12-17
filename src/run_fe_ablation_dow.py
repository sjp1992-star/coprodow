"""Feature-engineering ablation on DOW (real cadence): does FE complexity pay
once OBL/ARRC correction is in place?

Mirror of the model-agnostic finding but along the FEATURE axis. For each base
model we vary the lag depth n_lags in {0, 1, 5} (n_lags=0 -> current frame only,
no temporal FE; n_lags=5 -> our default 264-dim lagged features) and report:

    static base x->y R2   vs   base + OBL/ARRC R2 (real cadence, causal D=1)

Expectation (to be reported honestly whatever it shows): deeper lag features
lift the STATIC base, but the OBL-corrected DEPLOYED accuracy is ~insensitive to
lag depth -- i.e. FE complexity does not pay once the correction layer is on,
mirroring the model-agnostic spread-collapse.

NET-NEW. Does not touch any canonical CSV / runner / paper / harness.

Every depth is trained and scored on the same assays: those with complete
5-lag features (1,585 training and 628 validation assays). Shallower depths
would otherwise keep a few more early assays (1,648/722 at n_lags=0,
1,632/706 at n_lags=1), so the comparison would mix depth with sample.
Ridge is reported with the other four classical bases; it is the one base
whose corrected accuracy moves with lag depth.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loaders import load_dow_data, prepare_dow_features
from arrc import RecursiveResidualCorrector
from oof_residuals import oof_base_residuals
import sparse_lab as sl

ADJUST_SIGMA = 18.0
SEEDS = [42, 52, 62]


def _r2(yt, yp):
    return sl._metrics(yt, yp)["r2"]


def make_model(name, seed):
    """The SAME base configurations as the real-cadence sweep.

    This used to build its own Ridge(alpha=1.0) / ElasticNet(alpha=0.01), so the
    ablation varied the base together with the feature depth it was supposed to
    isolate.  With the corrected assay labels those fixed alphas are catastrophic
    (Ridge validation R2 = -24), which surfaced the inconsistency.  Importing
    `make_base` keeps one definition of every base.
    """
    from run_sparse_lab_dow import make_base
    seeded = name in ("RandomForest", "XGBoost", "HistGBDT")
    return make_base(name, seed, []), seeded


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sparse_lab/dow_fe_ablation.csv")
    args = ap.parse_args()
    tr_df, va_df = load_dow_data(remove_y_spikes=True, remove_interpolated_y=True)
    models = ["Ridge", "ElasticNet", "RandomForest", "XGBoost", "HistGBDT"]
    rows = []
    # The assays with complete 5-lag features define one common sample for all depths.
    feats = {k: prepare_dow_features(tr_df, va_df, n_lags=k, return_times=True) for k in (0, 1, 5)}
    t5_tr, t5_va = feats[5][5], feats[5][6]
    for n_lags in [0, 1, 5]:
        Xtr, Xva, ytr, yva, feat, t_tr, t_va = feats[n_lags]
        i_tr = np.flatnonzero(np.isin(t_tr, t5_tr))
        i_va = np.flatnonzero(np.isin(t_va, t5_va))
        assert len(i_tr) == len(t5_tr) and len(i_va) == len(t5_va), "common sample not found"
        assert np.allclose(t_tr[i_tr], t5_tr) and np.allclose(t_va[i_va], t5_va), "assay order differs"
        Xtr, ytr, Xva, yva = Xtr[i_tr], ytr[i_tr], Xva[i_va], yva[i_va]
        n_te = len(yva)
        mte = sl.make_lab_schedule(n_te, 1, "regular")   # real cadence: every obs is a lab
        D = 1
        prior = float(ytr[-1])
        for name in models:
            stochastic = name in ("RandomForest", "XGBoost", "HistGBDT")
            seeds = SEEDS if stochastic else [42]
            bvals, avals = [], []
            for seed in seeds:
                model, _ = make_model(name, seed)
                with np.errstate(all="ignore"):
                    model.fit(Xtr, ytr)
                    yb_tr = np.asarray(model.predict(Xtr), float)
                    yb_te = np.asarray(model.predict(Xva), float)
                bvals.append(_r2(yva, yb_te))
                # Corrector on OUT-OF-FOLD base residuals (rolling-origin), not
                # in-sample. Deployment yb_te unchanged -> static base spread unaffected.
                def _fp(X_tr, y_tr, X_te, _n=name, _s=seed):
                    mm = make_model(_n, _s)[0]
                    mm.fit(X_tr, y_tr)
                    return mm.predict(X_te)
                with np.errstate(all="ignore"):
                    y_oof, yb_oof = oof_base_residuals(_fp, Xtr, ytr, n_splits=5)
                c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=ADJUST_SIGMA)
                c.fit(y_oof, yb_oof)
                avals.append(_r2(yva, sl.sparse_arrc(yb_te, yva, mte, D, c)))
            rows.append(dict(n_lags=n_lags, model=name, n_feat=Xtr.shape[1],
                             n_train=len(ytr), n_val=n_te,
                             base=round(float(np.mean(bvals)), 3),
                             arrc=round(float(np.mean(avals)), 3)))
            print(f"[ok] n_lags={n_lags} {name:12s} n_feat={Xtr.shape[1]:3d} "
                  f"base={np.mean(bvals):.3f} arrc={np.mean(avals):.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    print("\n=== FE ablation on one common sample (assays with complete 5-lag features) ===")
    piv_b = df.pivot(index="model", columns="n_lags", values="base")
    piv_a = df.pivot(index="model", columns="n_lags", values="arrc")
    print("static base x->y R2 by lag depth:\n", piv_b.round(3).to_string())
    print("\nbase + OBL/ARRC R2 by lag depth:\n", piv_a.round(3).to_string())
    print("\nrange across lag depths (max-min), per model:")
    for m in piv_b.index:
        print(f"  {m:12s} base spread={piv_b.loc[m].max()-piv_b.loc[m].min():+.3f}   "
              f"arrc spread={piv_a.loc[m].max()-piv_a.loc[m].min():+.3f}")
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
