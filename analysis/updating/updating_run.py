#!/usr/bin/env python3
"""Runner of the model-updating comparison: one cell = (process, base, seed, feedback density).

  python analysis/updating/updating_run.py --process fcc --base PLS --seed 42 --density 10 --out-dir OUT
  (from the package root; run_cells.sh lists every run used for the paper)

FCC density = retention percent (random_uniform masks of the canonical sweep,
D = 0).  Dow density = k: every k-th assay returns (k = 1 is the real cadence);
the same thinning is applied to the training assays (offset = seed index mod k),
D = 1 assay.  The base model, its OOF residuals and the training-calibrated EMA
are the canonical ones (make_base, oof_base_residuals, RecursiveResidualCorrector
with max_abs_adjust_sigma = 18), so the "none" scenario reproduces the released
EMA numbers.

Arms
  static         canonical base, no feedback
  ema            canonical base + training-calibrated EMA (the control)
  persistence    last returned value
  PLS base:      rpls   (EW-RPLS, forgetting factor), mwpls (moving-window PLS)
  HistGBDT base: mwgb   (moving-window retraining, at most one refit per 24 h)
  <arm>+ema      dual updating: the same model update plus an EMA bias layer on
                 the updated model's own residuals
Hyperparameters of every updating arm (components k and lambda or W for PLS, W
for HistGBDT, and the bias-layer alpha for the dual arms) are chosen on the
training labels only, by forward simulation.  With --oracle-grid every grid value
is also deployed (rows with selected = False) to bound what tuning on the
deployment period itself could reach.

Scenarios (deployment period only): none, bias_step, gain_step, gain_drift,
outliers.  With --robust, the EMA and the selected updaters (pure and dual) are
re-run with the same innovation gate (Huber clipping at 3 robust SD of a rolling
scale; suffix _rob) and with hard rejection (suffix _rej).

Writes OUT/rows.csv (append, resumable) and OUT/cache/<cell>_*.npz / .json.
rows.csv and the cache hold quantities in the units of the target (MSE, MAE, the
training slope and standard deviation and, with --save-pred, the per-step targets and
predictions); for Dow they must not be redistributed.  updating_analyze.py and
cell_summary.py reduce them to scale-free summaries (relative MSE changes, R2, counts).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")      # the package's src/
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)

import updating_core as tc  # noqa: E402

LAMBDA_NEFF = [5, 10, 15, 25, 50, 100, 200, 400, 800, 1600, 3200, np.inf]
W_PLS = [10, 15, 25, 50, 100, 200, 400, 800, 1600, 3200, np.inf]
W_GB = [100, 200, 400, 800, 1600, 3200, np.inf]
K_PLS = [1, 2, 3, 5]                     # plus the base model's own CV choice
EMA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]   # the canonical alpha grid
DEFAULT_SIZE = {"none": 0.0, "bias_step": 1.0, "gain_step": 0.5, "gain_drift": 1.0, "outliers": 5.0}
PERTURB_INPUT = {"fcc": "Feature_01_t-0",                              # fossil feed flow
                 "dow": "x5:Primary Column Feed Flow from Feed Column"}  # feed flow, current hour
SEEDS = [42, 52, 62, 72]
CADENCE_H = 24.0
GATE_C = 3.0
ROW_COLS = ["method", "hyper", "selected", "mse", "r2", "mae", "post_mse", "post_r2", "post_mae",
            "pre_mse", "pre_r2", "pre_mae", "n_refits", "train_sim_mse", "n_rejected", "n_clipped"]


def lam_of(neff):
    return 1.0 if not np.isfinite(neff) else 1.0 - 1.0 / float(neff)


def hstr(h):
    return "|".join(f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v) for v in h)


def load(process):
    from run_base_model_swap import load_dow, load_fcc
    if process == "fcc":
        d = load_fcc()
        Xtr, Xte, ytr, yte = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
        ttr = np.arange(len(ytr)) / 6.0
        tte = np.arange(len(yte)) / 6.0
    else:
        d = load_dow(identification="certified", remove_y_spikes=True)
        Xtr, Xte, ytr, yte = d["X_train"], d["X_val"], d["y_train"], d["y_val"]
        ttr, tte = d["t_train"], d["t_val"]
    return d, Xtr, Xte, ytr, yte, np.asarray(ttr, float), np.asarray(tte, float)


def masks(process, density, n_tr, n_te, seed):
    if process == "fcc":
        import run_sparse_lab_sweep as runner
        mtr, mte = runner.build_masks("random_uniform", float(density), n_tr, n_te, seed)
        return mtr, mte, 0
    k = int(density)
    off = SEEDS.index(seed) % k if seed in SEEDS else 0
    mtr = np.zeros(n_tr, bool)
    mtr[off::k] = True
    mte = np.zeros(n_te, bool)
    mte[off::k] = True
    return mtr, mte, 1


def make_base(process, name, seed, kiv):
    if process == "fcc":
        import run_sparse_lab_sweep as runner
        return runner.make_base(name, seed, kiv)
    import run_sparse_lab_dow as runner
    return runner.make_base(name, seed, kiv)


def score_block(y_true, yhat, ev, post, pre):
    out = {}
    for tag, m in (("", ev), ("post_", ev & post), ("pre_", ev & pre)):
        if m.sum() < 5:
            continue
        mt = tc.metrics(y_true[m], yhat[m])
        out.update({f"{tag}mse": mt["mse"], f"{tag}r2": mt["r2"], f"{tag}mae": mt["mae"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", choices=["fcc", "dow"], required=True)
    ap.add_argument("--base", choices=["PLS", "HistGBDT"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--density", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scenarios", nargs="+", default=list(tc.SCENARIOS))
    ap.add_argument("--sizes", nargs="*", type=float, default=None,
                    help="override the scenario size (same list for every scenario except none)")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--robust-scenarios", nargs="*", default=None,
                    help="restrict the robust re-runs to these scenarios (default: all)")
    ap.add_argument("--oracle-grid", action="store_true")
    ap.add_argument("--save-pred", action="store_true")
    ap.add_argument("--families", nargs="*", default=None,
                    help="updating families to run (default: rpls mwpls for PLS, mwgb for HistGBDT); "
                         "frz = the matched static control (PLS, k and alpha re-selected, never updated), "
                         "frzgb = the same for HistGBDT (alpha re-selected)")
    a = ap.parse_args()

    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    from oof_residuals import oof_base_residuals

    t0 = time.time()
    os.makedirs(os.path.join(a.out_dir, "cache"), exist_ok=True)
    rows_csv = os.path.join(a.out_dir, "rows.csv")
    dens_tag = f"{a.density:g}"
    cell = f"{a.process}_{a.base}_s{a.seed}_d{dens_tag}"
    done = set()
    if os.path.exists(rows_csv):
        prev = pd.read_csv(rows_csv)
        prev = prev[prev["cell"] == cell]
        done = set(zip(prev["scenario"], prev["size"].round(6)))

    d, Xtr, Xte, ytr, yte, ttr, tte = load(a.process)
    n_tr, n_te = len(ytr), len(yte)
    mtr, mte, D = masks(a.process, a.density, n_tr, n_te, a.seed)
    tr = np.flatnonzero(mtr)
    n_lab = len(tr)
    Xl, yl, tl = Xtr[tr], ytr[tr], ttr[tr]

    # ---- canonical base, OOF residuals, training-calibrated EMA ----------------
    base = make_base(a.process, a.base, a.seed, d["kiv_indices"])
    with np.errstate(all="ignore"):
        base.fit(Xl, yl)
        yb = np.asarray(base.predict(Xte), float)

    def _fp(X_tr, y_tr, X_te):
        m = make_base(a.process, a.base, a.seed, d["kiv_indices"])
        m.fit(X_tr, y_tr)
        return m.predict(X_te)
    with np.errstate(all="ignore"):
        y_oof, yb_oof = oof_base_residuals(_fp, Xl, yl, n_splits=5)
    corr = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=18.0)
    corr.fit(y_oof, yb_oof)
    alpha, r0 = float(corr.ema_alpha), float(corr.r0_)
    prior = float(yl[-1])
    oof_resid = y_oof - yb_oof
    ema_gate_scale = tc.robust_scale(tc.ema_training_innovations(oof_resid, alpha))

    if a.process == "fcc":
        ev = sl.honest_eval_mask(mte, D, n_te)
    else:
        ev = np.ones(n_te, bool) if int(a.density) == 1 else ~mte
    u = (tte - tte[0]) / (tte[-1] - tte[0])
    post = u >= 0.25
    pre = ~post

    # ---- perturbed input, standardised with training statistics ---------------
    fn = list(d["feat_names"])
    j = fn.index(PERTURB_INPUT[a.process])
    mu_z, sd_z = float(Xl[:, j].mean()), float(Xl[:, j].std())
    z_tr = (Xl[:, j] - mu_z) / sd_z
    z_te = (Xte[:, j] - mu_z) / sd_z
    sigma_y = float(yl.std())
    slope = float(np.cov(yl, z_tr, bias=True)[0, 1] / np.var(z_tr))
    zoh_frac = tc.zoh_unexplained_fraction(z_te, mte, D)

    # ---- updating families: hyper grid + factory --------------------------------
    if a.base == "PLS":
        k_cv = int(base.model_.n_components_)
        mean, scale = base.scaler_.mean_, base.scaler_.scale_
        ks = sorted(set(K_PLS + [k_cv]))
        fam = {
            "rpls": ([(kk, g) for kk in ks for g in LAMBDA_NEFF],
                     lambda h: (lambda: tc.ScaledLinear(tc.EWRPLS(h[0], lam_of(h[1])), mean, scale))),
            "mwpls": ([(kk, g) for kk in ks for g in W_PLS
                       if (not np.isfinite(g)) or (kk + 2 <= g <= n_lab)],
                      lambda h: (lambda: tc.ScaledLinear(
                          tc.MWPLS(h[0], int(h[1]) if np.isfinite(h[1]) else 10 ** 9), mean, scale))),
            "frz": ([(kk, 0) for kk in ks],
                    lambda h: (lambda: tc.ScaledLinear(tc.Frozen(tc.EWRPLS(h[0], 1.0)), mean, scale))),
        }
        default_fams = ["rpls", "mwpls"]
    else:
        k_cv = -1

        def gb_factory():
            return make_base(a.process, "HistGBDT", a.seed, d["kiv_indices"])
        fam = {
            "mwgb": ([(0, g) for g in W_GB if (not np.isfinite(g)) or g <= n_lab],
                     lambda h: (lambda: tc.MWRefit(gb_factory, int(h[1]) if np.isfinite(h[1]) else 10 ** 9,
                                                   CADENCE_H))),
            "frzgb": ([(0, 0)], lambda h: (lambda: tc.MWRefit(gb_factory, 10 ** 9, np.inf))),
        }
        default_fams = ["mwgb"]
    use = a.families if a.families else default_fams
    bad = [f for f in use if f not in fam]
    if bad:
        raise SystemExit(f"unknown families for {a.base}: {bad}")
    fam = {k_: v for k_, v in fam.items() if k_ in use}

    # ---- training-only selection (forward simulation on the training labels) ---
    # cached per cell: the selection depends only on the training labels, never on
    # the scenario, so later invocations for other scenarios reuse it
    import pickle
    sel_pkl = os.path.join(a.out_dir, "cache", f"{cell}_selection.pkl")
    ct = time.time()
    sel = {}
    cached = None
    if os.path.exists(sel_pkl):
        with open(sel_pkl, "rb") as f:
            cached = pickle.load(f)
    for name, (grid, mk) in fam.items():
        if cached is not None and name in cached and list(cached[name]["grid"]) == list(grid):
            sel[name] = dict(cached[name], mk=mk)
            continue
        errs = {h: tc.forward_sim_labels(mk(h), Xl, yl, tl) for h in grid}
        pure_mse = {h: float(np.mean(e ** 2)) for h, e in errs.items()}
        best_pure = min(grid, key=lambda h: pure_mse[h])
        dual = {}
        for h, e in errs.items():
            cand = {al: float(np.mean(tc.dual_errors(e, al) ** 2)) for al in EMA_GRID}
            al_best = min(EMA_GRID, key=lambda al: cand[al])
            dual[h] = (al_best, cand[al_best])
        best_dual = min(grid, key=lambda h: dual[h][1])
        sel[name] = {
            "grid": grid, "mk": mk, "pure_mse": pure_mse, "dual": dual,
            "best_pure": best_pure, "best_dual": best_dual,
            "d0": {h: float(np.mean(errs[h])) for h in grid},
            "gate_pure": tc.robust_scale(errs[best_pure]),
            "gate_dual": tc.robust_scale(tc.dual_errors(errs[best_dual], dual[best_dual][0])),
        }
    merged = dict(cached or {})          # keep families cached by other invocations
    merged.update({nm: {kk: vv for kk, vv in v.items() if kk != "mk"} for nm, v in sel.items()})
    with open(sel_pkl, "wb") as f:
        pickle.dump(merged, f)
    summ = {nm: {"pure": hstr(v["best_pure"]), "dual": hstr(v["best_dual"]) + f"|a={v['dual'][v['best_dual']][0]:g}"}
            for nm, v in sel.items()}
    print(f"[{cell}] n_lab={n_lab} k_cv={k_cv} alpha={alpha} sel={summ} zoh_frac={zoh_frac:.3f} "
          f"slope={slope:.3f} ({time.time() - ct:.0f}s selection)", flush=True)
    sel_json = os.path.join(a.out_dir, "cache", f"{cell}_selection.json")
    prev_sel = {}
    if os.path.exists(sel_json):
        with open(sel_json) as f:
            prev_sel = json.load(f).get("selection", {})
    with open(sel_json, "w") as f:
        json.dump({"cell": cell, "alpha": alpha, "r0": r0, "n_lab": n_lab, "k_cv": k_cv,
                   "ema_gate_scale": ema_gate_scale, "zoh_frac": zoh_frac, "slope": slope,
                   "sigma_y": sigma_y,
                   "selection": {**prev_sel, **{nm: {"best_pure": hstr(v["best_pure"]), "best_dual": hstr(v["best_dual"]),
                                      "alpha_dual": v["dual"][v["best_dual"]][0],
                                      "pure_mse": {hstr(h): m for h, m in v["pure_mse"].items()},
                                      "dual_mse": {hstr(h): m[1] for h, m in v["dual"].items()},
                                      "gate_pure": v["gate_pure"], "gate_dual": v["gate_dual"]}
                                 for nm, v in sel.items()}}}, f, indent=1)

    # ---- scenarios -------------------------------------------------------------
    header = os.path.exists(rows_csv)
    Xidx = np.arange(n_te)[:, None]
    for scen in a.scenarios:
        sizes = [0.0] if scen == "none" else (a.sizes if a.sizes else [DEFAULT_SIZE[scen]])
        for size in sizes:
            if (scen, round(float(size), 6)) in done:
                print(f"[{cell}] skip {scen} {size} (done)", flush=True)
                continue
            st = time.time()
            if scen == "outliers":
                y_true, y_lab, flag = tc.make_perturbation(
                    scen, yte, u, z_te, sigma_y=sigma_y, slope=slope, size=0.0, label_mask=mte,
                    seed=a.seed + 7, outlier_k=float(size))
            else:
                y_true, y_lab, flag = tc.make_perturbation(
                    scen, yte, u, z_te, sigma_y=sigma_y, slope=slope, size=float(size),
                    label_mask=mte, seed=a.seed + 7)
            keys = {"cell": cell, "process": a.process, "base_model": a.base, "seed": a.seed,
                    "density": a.density, "D": D, "scenario": scen, "size": float(size),
                    "n_lab_train": n_lab, "n_returned": int(mte.sum()), "n_eval": int(ev.sum()),
                    "alpha": alpha, "k_cv": k_cv, "zoh_frac": zoh_frac, "slope": slope,
                    "sigma_y": sigma_y, "n_outliers": int(flag.sum())}
            rows = []
            preds = {}

            def add(method, yhat, hyper="", selected=True, extra=None):
                r = {**keys, "method": method, "hyper": hyper, "selected": bool(selected),
                     **score_block(y_true, yhat, ev, post, pre)}
                if extra:
                    r.update(extra)
                rows.append(r)

            pers = sl.sparse_persistence(y_lab, mte, D, prior_lab_value=prior)
            add("persistence", pers)
            add("static", yb)
            ema_c = sl.sparse_arrc(yb, y_lab, mte, D, corr)          # canonical operator
            add("ema", ema_c, hyper=f"{alpha:g}")
            preds.update(persistence=pers, static=yb, ema=ema_c)
            for al in EMA_GRID:                                      # oracle gains, diagnostic
                if abs(al - alpha) < 1e-12:
                    continue
                out = tc.run_stream(tc.FrozenStream(yb), Xidx, y_lab, mte, D, tte, alpha=al, d0=r0)
                add("ema", out["yhat"], hyper=f"{al:g}", selected=False)
            for name, v in sel.items():
                hs = v["grid"] if a.oracle_grid else sorted({v["best_pure"], v["best_dual"]}, key=str)
                for h in hs:
                    m = v["mk"](h)()
                    m.init_batch(Xl, yl, float(tte[0]))
                    out = tc.run_stream(m, Xte, y_lab, mte, D, tte)
                    al_h = v["dual"][h][0]
                    ydual = tc.bias_layer_post(out, y_lab, al_h, v["d0"][h])
                    nref = getattr(m, "n_refits", np.nan)
                    add(name, out["yhat"], hyper=hstr(h), selected=(h == v["best_pure"]),
                        extra={"n_refits": nref, "train_sim_mse": v["pure_mse"][h]})
                    add(name + "+ema", ydual, hyper=hstr(h) + f"|a={al_h:g}",
                        selected=(h == v["best_dual"]),
                        extra={"n_refits": nref, "train_sim_mse": v["dual"][h][1]})
                    if h == v["best_pure"]:
                        preds[name] = out["yhat"]
                    if h == v["best_dual"]:
                        preds[name + "+ema"] = ydual
            if a.robust and (a.robust_scenarios is None or scen in a.robust_scenarios):
                for gmode, suffix in (("huber", "_rob"), ("reject", "_rej")):
                    g = tc.Gate(GATE_C, ema_gate_scale, mode=gmode)
                    out = tc.run_stream(tc.FrozenStream(yb), Xidx, y_lab, mte, D, tte, gate=g,
                                        alpha=alpha, d0=r0)
                    add("ema" + suffix, out["yhat"], hyper=f"{alpha:g}",
                        extra={"n_rejected": g.n_rejected, "n_clipped": g.n_clipped})
                    preds["ema" + suffix] = out["yhat"]
                    for name, v in sel.items():
                        for variant, h, al, sc in (
                                ("", v["best_pure"], None, v["gate_pure"]),
                                ("+ema", v["best_dual"], v["dual"][v["best_dual"]][0], v["gate_dual"])):
                            m = v["mk"](h)()
                            m.init_batch(Xl, yl, float(tte[0]))
                            g = tc.Gate(GATE_C, sc, mode=gmode)
                            out = tc.run_stream(m, Xte, y_lab, mte, D, tte, gate=g, alpha=al,
                                                d0=v["d0"][h] if al is not None else 0.0)
                            add(name + variant + suffix, out["yhat"], hyper=hstr(h),
                                extra={"n_rejected": g.n_rejected, "n_clipped": g.n_clipped})
                            preds[name + variant + suffix] = out["yhat"]
            df = pd.DataFrame(rows)
            # fixed column set: a new file gets the full canonical header; an existing file
            # keeps its own header (older files without the gate columns stay readable)
            if os.path.exists(rows_csv) and os.path.getsize(rows_csv) > 0:
                with open(rows_csv) as fh:
                    cols = fh.readline().strip().split(",")
                header = True
                lost = [c for c in df.columns if c not in cols and df[c].notna().any()]
                if lost:
                    print(f"[{cell}] warning: columns {lost} not in the existing header of {rows_csv}", flush=True)
            else:
                cols = list(keys) + ROW_COLS
                header = False
            df = df.reindex(columns=cols)
            # one write() with O_APPEND, so concurrent runs appending to the same rows.csv
            # cannot interleave partial lines
            data = df.to_csv(header=not header, index=False).encode()
            fd = os.open(rows_csv, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
            header = True
            if a.save_pred:
                np.savez_compressed(
                    os.path.join(a.out_dir, "cache", f"{cell}_{scen}_{size:g}.npz"),
                    y_true=y_true.astype(np.float32), y_lab=y_lab.astype(np.float32),
                    ev=ev, post=post, mte=mte, u=u.astype(np.float32),
                    **{kk: np.asarray(vv, np.float32) for kk, vv in preds.items()})
            sm = df[df["selected"]].set_index("method")["r2"].round(4).to_dict()
            print(f"[{cell}] {scen} size={size:g}: {sm} ({time.time() - st:.0f}s)", flush=True)
    print(f"[{cell}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
