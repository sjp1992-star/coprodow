#!/usr/bin/env python3
"""Per-assay trace of one Dow real-cadence cell, computed with the pipeline's own functions.

Figures 1 and 6 read this trace.  It is computed with the functions of src/run_sparse_lab_dow.py: the same loader
call, base model, masks, out-of-fold residuals, correctors and sparse_lab operators as the canonical cell (schedule
regular, L = 1, D = 1).  The script checks itself against the result CSV (static, corrected and persistence R2 of
that cell) and, with --compare, against an earlier trace.

The output holds Dow assay values: it needs the Dow data and must not be redistributed.

    python make_dow_trace.py <out dir> [--bundle DIR] [--base HistGBDT] [--seed 42] [--compare trace.csv]
Writes <out dir>/dow_trace_<base>_<seed>.csv and .json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRACE_MODES = {"ema": "ema_adaptive", "obl": "qin_obl"}     # trace column suffix -> corrector mode


def r2(y, p):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parents[2]), help="package root")
    ap.add_argument("--base", default="HistGBDT")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compare", default=None, help="earlier trace CSV to compare with")
    ap.add_argument("--tol", type=float, default=5e-4, help="largest accepted |R2 - canonical CSV|")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.bundle) / "src"))
    import run_sparse_lab_dow as R                       # noqa: E402  (sets OMP_NUM_THREADS like the runner)
    from data_loaders import DOW_DIR, _dow_hours         # noqa: E402
    sl = R.sl

    # ---- the canonical cell, as run_sparse_lab_dow.run() computes it ----
    data = R.load_dow(identification="certified", remove_y_spikes=True)
    Xtr, Xte, ytr, yte = data["X_train"], data["X_val"], data["y_train"], data["y_val"]
    tte, kiv = data["t_val"], data["kiv_indices"]
    n_tr, n_te, D = len(ytr), len(yte), 1
    mtr, mte = R.build_masks("regular", 1, n_tr, n_te, a.seed)
    tr_idx = np.flatnonzero(mtr)
    with np.errstate(all="ignore"):
        model = R.make_base(a.base, a.seed, kiv)
        model.fit(Xtr[tr_idx], ytr[tr_idx])
        yb_te = np.asarray(model.predict(Xte), dtype=float)
    prior = float(ytr[tr_idx][-1])

    def _fp(X_tr, y_tr, X_te):
        m = R.make_base(a.base, a.seed, kiv)
        m.fit(X_tr, y_tr)
        return m.predict(X_te)
    with np.errstate(all="ignore"):
        y_oof, yb_oof = R.oof_base_residuals(_fp, Xtr[tr_idx], ytr[tr_idx], n_splits=5)
    corr = {}
    for key, mode in TRACE_MODES.items():
        c = R.RecursiveResidualCorrector(mode=mode, max_abs_adjust_sigma=R.ADJUST_SIGMA)
        with np.errstate(all="ignore"):
            c.fit(y_oof, yb_oof)
        corr[key] = c
    ev = sl.honest_eval_mask(mte, D, n_te)
    pers = sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
    pred = {k: sl.sparse_arrc(yb_te, yte, mte, D, c) for k, c in corr.items()}

    # ---- per-assay bookkeeping ----
    src = sl.returned_source_index(mte, D, n_te)
    lab = np.flatnonzero(mte)
    n_ret = np.where(src >= 0, np.searchsorted(lab, src, side="right"), 0)
    age = np.where(src >= 0, tte - tte[np.clip(src, 0, None)], np.nan)
    gain = np.array([corr["obl"]._gain(n - 1) if n >= 1 else np.nan for n in n_ret])
    raw = pd.read_csv(DOW_DIR / "ImpurityDataset_Validation.csv", usecols=["Date"])
    origin = pd.to_datetime(raw["Date"].iloc[0])
    t0 = _dow_hours(raw["Date"])[0]
    when = (origin + pd.to_timedelta(tte - t0, unit="h")).round("min")
    tr = pd.DataFrame(dict(assay=np.arange(1, n_te + 1), datetime=when.strftime("%Y-%m-%d %H:%M"), t_hours=tte,
                           n_returned=n_ret, feedback_age_h=age, y_lab=yte, y_static=yb_te, y_ema=pred["ema"],
                           y_obl=pred["obl"], delta_ema=pred["ema"] - yb_te, delta_obl=pred["obl"] - yb_te,
                           gain_obl=gain))
    tr = tr[ev].reset_index(drop=True)

    # ---- self-check against the canonical result CSV ----
    y = tr.y_lab.values
    got = dict(static=r2(y, tr.y_static.values), ema=r2(y, tr.y_ema.values), obl=r2(y, tr.y_obl.values),
               persistence=r2(yte[ev], pers[ev]))
    csv = pd.read_csv(Path(a.bundle) / "results/sparse_lab/dow_real_cadence_classical.csv")
    row = csv[(csv.base_model == a.base) & (csv.seed == a.seed) & (csv.schedule == "regular") & (csv.D_steps == D)]
    want = dict(static=float(row[row["mode"] == "ema_adaptive"].base_test_r2.iloc[0]),
                ema=float(row[row["mode"] == "ema_adaptive"].arrc_r2.iloc[0]),
                obl=float(row[row["mode"] == "qin_obl"].arrc_r2.iloc[0]),
                persistence=float(row[row["mode"] == "ema_adaptive"].persistence_r2.iloc[0]))
    alpha_csv = float(row[row["mode"] == "ema_adaptive"].ema_alpha.iloc[0])
    dev = {k: got[k] - want[k] for k in got}
    print("R2 trace vs canonical CSV:", {k: f"{got[k]:.5f} / {want[k]:.5f}" for k in got})
    ok = max(abs(v) for v in dev.values()) <= a.tol and abs(corr["ema"].ema_alpha - alpha_csv) < 1e-9

    meta = dict(base_model=a.base, seed=a.seed,
                cell="Dow real cadence: schedule=regular, L=1, D=1 (certified assays, spikes removed)",
                produced_by="figures/src/make_dow_trace.py (functions of src/run_sparse_lab_dow.py)",
                n_train_assays=int(len(tr_idx)), n_scored_assays=int(len(tr)),
                period=[tr.datetime.iloc[0], tr.datetime.iloc[-1]], alpha_hat_ema=float(corr["ema"].ema_alpha),
                delta_initial=float(corr["ema"].r0_), clip_bound=float(R.ADJUST_SIGMA * corr["ema"].resid_std_),
                r2=dict(static=got["static"], ema=got["ema"], obl=got["obl"], persistence=got["persistence"]),
                rmse=dict(static=rmse(y, tr.y_static.values), ema=rmse(y, tr.y_ema.values),
                          obl=rmse(y, tr.y_obl.values)),
                canonical_csv_r2=want, max_abs_r2_deviation=max(abs(v) for v in dev.values()), check_passed=bool(ok))
    if a.compare:
        old = pd.read_csv(a.compare)
        cols = ["t_hours", "n_returned", "feedback_age_h", "y_lab", "y_static", "y_ema", "y_obl", "gain_obl"]
        same_len = len(old) == len(tr)
        diff = {c: float(np.nanmax(np.abs(old[c].values - tr[c].values))) for c in cols} if same_len else "length differs"
        meta["compare"] = dict(file=str(a.compare), datetime_equal=bool(same_len and (old.datetime == tr.datetime).all()),
                               max_abs_diff=diff)
        print("compare with", a.compare, meta["compare"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = out / f"dow_trace_{a.base}_{a.seed}"
    tr.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.6f")
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {stem}.csv ({len(tr)} assays) and .json; check {'passed' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit(f"trace does not reproduce the canonical cell: {dev}")


if __name__ == "__main__":
    main()
