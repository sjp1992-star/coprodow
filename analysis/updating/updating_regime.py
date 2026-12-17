#!/usr/bin/env python3
"""Regime map ("where each approach applies") from the size-sweep rows.

  python analysis/updating/updating_regime.py --rows REGIME/rows.csv [MAIN/rows.csv] --out DIR

For each process, feedback density and change size m, the effect of model
updating against the control (static PLS + training-calibrated EMA),
100 (MSE / MSE_ema - 1), mean over masks (negative = better than the control):

  sel_pure / sel_dual   the updating family chosen on the TRAINING labels
                        (EW-RPLS or MW-PLS, whichever has the lower forward-
                        simulation MSE; pure or dual updating respectively).
                        This is the honest arm and the one in the figure.
  best_pure / best_dual the better of the two families AFTER deployment
                        (generous to model updating; CSV only).

It also reports the excess error each injected change causes, per method,
relative to the same method in the unperturbed run:
  100 (MSE_method(m) - MSE_method(0)) / MSE_ema(0)
which is the damage the change does to that method.  At small |m| this is
dominated by the cross term 2 E[e delta] between the injected change and drift
already present in the data, whose sign depends on the sign of m; the sweep has
both signs for that reason, and sym_* columns average +m and -m.

Writes regime_<scenario>.csv (and _by_mask, _symmetric, _quadfit, _breakeven) and, unless
--no-fig, a figure regime_<scenario>.pdf/.png of the sweep.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

GAP_H = {"fcc": lambda d: (1.0 / (d / 100.0)) / 6.0,            # retention % -> mean gap, hours
         "dow": lambda k: 9.54 * k}                              # Dow validation mean gap 9.54 h
PURE = ["rpls", "mwpls"]
SEEDS = [42, 52, 62, 72]


def mask_key(process, density, seed):
    """Identity of the feedback mask.  Dow thins every k-th assay with offset
    SEEDS.index(seed) % k, so k = 1 has one mask and k = 2 two; FCC masks
    differ by seed."""
    if process == "dow":
        k = int(density)
        return f"k{k}o{(SEEDS.index(int(seed)) % k) if int(seed) in SEEDS else 0}"
    return f"s{int(seed)}"
ARMS = ["persistence", "static", "ema", "rpls", "mwpls", "rpls+ema", "mwpls+ema", "frz", "frz+ema"]


def load(paths, scenario):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[(df["base_model"] == "PLS") & df["selected"] & df["method"].isin(ARMS)]
    df = df.drop_duplicates(subset=["cell", "scenario", "size", "method"], keep="last")
    sc = df[df["scenario"].isin([scenario, "none"])].copy()
    sc.loc[sc["scenario"] == "none", "size"] = 0.0
    # identical masks (Dow k = 1, 2) are one replicate, not several
    sc["mask"] = [mask_key(p, d, s) for p, d, s in zip(sc["process"], sc["density"], sc["seed"])]
    sc = sc.sort_values("seed").drop_duplicates(subset=["process", "density", "mask", "scenario", "size", "method"],
                                                keep="first")
    sc["cell"] = sc["process"] + "_" + sc["mask"] + "_d" + sc["density"].map(lambda v: f"{v:g}")
    return sc


def per_mask(sc):
    rows = []
    for (proc, dens, cell), g in sc.groupby(["process", "density", "cell"]):
        mse = g.pivot_table(index="size", columns="method", values="mse")
        tsim = g.groupby("method")["train_sim_mse"].first()
        # a cell whose updating arms have not run yet (matched control only) is skipped
        if 0.0 not in mse.index or "ema" not in mse.columns or not all(
                f in mse.columns and f + "+ema" in mse.columns for f in PURE):
            continue
        fam_pure = min(PURE, key=lambda f: tsim.get(f, np.inf))
        fam_dual = min(PURE, key=lambda f: tsim.get(f + "+ema", np.inf))
        zf = float(g["zoh_frac"].iloc[0])
        base0 = mse.loc[0.0]
        for size, r in mse.iterrows():
            rel = 100 * (r / r["ema"] - 1)
            exc = 100 * (r - base0) / base0["ema"]
            out = {"process": proc, "density": dens, "cell": cell, "size": size,
                   "gap_h": GAP_H[proc](dens), "zoh_frac": zf,
                   "fam_pure": fam_pure, "fam_dual": fam_dual}
            for m in ARMS:
                if m in rel.index:
                    out[m] = rel[m]
                    out["exc_" + m] = exc[m]
            out["sel_pure"] = rel[fam_pure]
            out["sel_dual"] = rel[fam_dual + "+ema"]
            out["best_pure"] = np.nanmin([rel.get("rpls", np.nan), rel.get("mwpls", np.nan)])
            out["best_dual"] = np.nanmin([rel.get("rpls+ema", np.nan), rel.get("mwpls+ema", np.nan)])
            out["exc_sel_pure"] = exc[fam_pure]
            out["exc_sel_dual"] = exc[fam_dual + "+ema"]
            # updating alone: the dual arm against the matched static control
            # (same training selection of k and alpha, never updated)
            if "frz+ema" in r.index and np.isfinite(r["frz+ema"]):
                out["upd_dual"] = 100 * (r[fam_dual + "+ema"] / r["frz+ema"] - 1)
                out["frz_vs_ema"] = rel["frz+ema"]
            else:
                out["upd_dual"] = np.nan
                out["frz_vs_ema"] = np.nan
            rows.append(out)
    return pd.DataFrame(rows)


def aggregate(pm):
    num = [c for c in pm.columns if c not in ("process", "density", "cell", "size", "fam_pure", "fam_dual")]
    agg = pm.groupby(["process", "density", "size"])[num].mean()
    agg["n_masks"] = pm.groupby(["process", "density", "size"])["cell"].nunique()
    for c in ("sel_pure", "sel_dual", "upd_dual"):
        agg[c + "_min"] = pm.groupby(["process", "density", "size"])[c].min()
        agg[c + "_max"] = pm.groupby(["process", "density", "size"])[c].max()
        agg[c + "_wins"] = pm.assign(w=pm[c] < 0).groupby(["process", "density", "size"])["w"].sum()
    agg = agg.reset_index()
    # symmetric average over +m and -m (cancels the linear cross term in the excess)
    sym = []
    for (proc, dens), g in agg.groupby(["process", "density"]):
        g = g.set_index("size")
        for s in g.index:
            if s > 0 and -s in g.index:
                r = {"process": proc, "density": dens, "abs_size": s}
                for c in ["exc_ema", "exc_sel_pure", "exc_sel_dual", "exc_persistence", "sel_pure", "sel_dual"]:
                    r["sym_" + c] = 0.5 * (g.loc[s, c] + g.loc[-s, c])
                sym.append(r)
    return agg, pd.DataFrame(sym)


def quad_fit(pm):
    """excess(m) = a m + b m^2 per (process, density, method), fitted on the sizes
    present with both signs (|m| <= 1).  b is the method's own sensitivity to a
    gain change; a is the cross term with drift already in the data."""
    out = []
    meths = {"ema": "exc_ema", "sel_pure": "exc_sel_pure", "sel_dual": "exc_sel_dual",
             "persistence": "exc_persistence", "rpls": "exc_rpls", "mwpls": "exc_mwpls",
             "rpls+ema": "exc_rpls+ema", "mwpls+ema": "exc_mwpls+ema"}
    for (proc, dens), g in pm.groupby(["process", "density"]):
        sizes = set(g["size"])
        both = sorted(s for s in sizes if s > 0 and -s in sizes)
        if not both:
            continue
        use = g[g["size"].isin([0.0] + both + [-s for s in both])]
        mm = use.groupby("size").mean(numeric_only=True)
        m = mm.index.values.astype(float)
        A = np.c_[m, m ** 2]
        r = {"process": proc, "density": dens, "gap_h": float(g["gap_h"].iloc[0]),
             "zoh_frac": float(g["zoh_frac"].mean()), "sizes": " ".join(f"{v:g}" for v in m),
             "n_masks_neg": int(g[g["size"] < 0]["cell"].nunique())}
        for name, col in meths.items():
            if col not in mm.columns:
                continue
            coef, *_ = np.linalg.lstsq(A, mm[col].values, rcond=None)
            r["a_" + name], r["b_" + name] = float(coef[0]), float(coef[1])
        out.append(r)
    return pd.DataFrame(out)


def breakeven(agg, cols=("sel_pure", "sel_dual", "upd_dual")):
    """Smallest |m| at which each column crosses zero (the arm starts to beat its
    reference), separately for m > 0 and m < 0, by linear interpolation between
    sweep points.  NaN = no crossing inside the sweep; 0 = already better at m = 0."""
    out = []
    for (proc, dens), g in agg.groupby(["process", "density"]):
        g = g.sort_values("size")
        r = {"process": proc, "density": dens, "gap_h": float(g["gap_h"].iloc[0]),
             "zoh_frac": float(g["zoh_frac"].mean())}
        for c in cols:
            if c not in g or g[c].isna().all():
                continue
            for side in (+1, -1):
                h = g[(g["size"] * side >= 0)].copy()
                h["am"] = h["size"].abs()
                h = h.sort_values("am")
                m, v = h["am"].values, h[c].values
                val = np.nan
                if len(v) and v[0] < 0:
                    val = 0.0
                else:
                    for i in range(1, len(v)):
                        if np.isfinite(v[i - 1]) and np.isfinite(v[i]) and v[i - 1] >= 0 > v[i]:
                            val = m[i - 1] + (m[i] - m[i - 1]) * v[i - 1] / (v[i - 1] - v[i])
                            break
                r[f"{c}_{'up' if side > 0 else 'down'}"] = val
        out.append(r)
    return pd.DataFrame(out)


def winner_figure(agg, scenario, path, tol=5.0):
    """Categorical map: which approach has the lowest MSE in each (interval, m) cell.
    Additive = the better of canonical static + EMA and the re-selected static + EMA;
    an updating arm 'wins' only if it is more than `tol` % below the best additive arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    procs = [p for p in ["fcc", "dow"] if p in set(agg["process"])]
    fig, axes = plt.subplots(1, len(procs), figsize=(3.6 * len(procs), 3.2), squeeze=False)
    cmap = ListedColormap(["#d9d9d9", "#4c78a8", "#f58518"])
    for j, proc in enumerate(procs):
        g = agg[agg["process"] == proc]
        gaps = sorted(g["gap_h"].unique())
        sizes = sorted(g["size"].unique())
        Z = np.full((len(sizes), len(gaps)), np.nan)
        T = np.empty((len(sizes), len(gaps)), dtype=object)
        for _, r in g.iterrows():
            add = min(0.0, r["frz_vs_ema"]) if np.isfinite(r.get("frz_vs_ema", np.nan)) else 0.0
            cand = {k_: v_ for k_, v_ in (("pure", r["sel_pure"]), ("dual", r["sel_dual"])) if np.isfinite(v_)}
            if not cand:
                continue
            best = min(cand, key=lambda k: cand[k])
            # relative gain of the best updating arm over the best additive arm, in %
            gain = 100 * ((1 + cand[best] / 100) / (1 + add / 100) - 1)
            k = 0 if gain > -tol else (1 if best == "pure" else 2)
            i, jj = sizes.index(r["size"]), gaps.index(r["gap_h"])
            Z[i, jj] = k
            T[i, jj] = f"{gain:+.0f}"
        ax = axes[0, j]
        ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5)
        for (yy, xx), v in np.ndenumerate(Z):
            if np.isfinite(v):
                ax.text(xx, yy, T[yy, xx], ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(gaps)))
        ax.set_xticklabels([f"{x:.2g}" for x in gaps], fontsize=7)
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([f"{s_:+g}" if s_ else "0" for s_ in sizes], fontsize=7)
        ax.set_xlabel("mean feedback interval (h)", fontsize=7.5)
        if j == 0:
            ax.set_ylabel("relative gain change m" if scenario != "bias_step" else "offset (sigma_y)", fontsize=7.5)
        ax.set_title(f"{proc.upper()}", fontsize=8)
    fig.subplots_adjust(wspace=0.18)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#d9d9d9", label=f"additive correction within {tol:g} %"),
                        Patch(color="#4c78a8", label="model updating (pure) better"),
                        Patch(color="#f58518", label="model updating + EMA better")],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("cell text: best updating arm vs best static + EMA, MSE change (%)", fontsize=7.5, y=1.0)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# Print size of the Supplementary Material: article, 11 pt, a4paper, margin = 1 in, so \textwidth =
# 210 mm - 2 in = 452.97 TeX pt (451.3 bp).  The figure is drawn at exactly that width and saved
# without cropping, so a font size here is the printed size (editor's minimum 8 pt).
SI_TEXTWIDTH_PT = 452.97
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "figure.titlesize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.bbox": None, "savefig.pad_inches": 0.0,
}
ROW_TITLE = {"sel_pure": "Updating alone vs static model + training-calibrated EMA",
             "upd_dual": "Updating + EMA vs static model + EMA tuned the same way"}
PROC_NAME = {"fcc": "FCC", "dow": "Dow"}
CELL_PT = 8.0


def _minus(s):
    return s.replace("-", "−")


def figure(agg, scenario, path, width_pt=SI_TEXTWIDTH_PT, source=None):
    """Sweep heat maps at print size.  Rows: updating alone vs the training-calibrated EMA
    (sel_pure) and, when the matched static control ran, updating + EMA vs a static model + EMA
    tuned the same way (upd_dual).  Columns: FCC and Dow.  Cell text = mean over masks, % MSE.
    Writes <path>.pdf, <path>.png and <path>.txt (input SHA-256 and every plotted number)."""
    import hashlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update(STYLE)
    procs = [p for p in ["fcc", "dow"] if p in set(agg["process"])]
    panels = [c for c in ("sel_pure", "upd_dual") if c in agg.columns and agg[c].notna().any()]
    sizes = sorted(agg["size"].unique())
    gaps = {p: sorted(agg.loc[agg["process"] == p, "gap_h"].unique()) for p in procs}
    W = width_pt / 72.27
    row_h = 0.62 + max(0.19 * len(sizes), 1.25)         # titles, ticks and labels + the heat map
    H = len(panels) * row_h + 0.25
    fig = plt.figure(figsize=(W, H), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, hspace=0.04, wspace=0.03)
    sfs = np.atleast_1d(fig.subfigures(len(panels), 1))
    norm = TwoSlopeNorm(vmin=-50, vcenter=0, vmax=100)
    cmap = plt.get_cmap("RdBu_r")
    ylab = ("offset step m\n(training-label SD)" if scenario == "bias_step" else "relative gain change m")
    prov = [f"figure: {os.path.basename(path)}.pdf  width {width_pt:.2f} TeX pt = {W:.4f} in, height {H:.3f} in",
            f"scenario: {scenario}"]
    if source:
        h = hashlib.sha256(open(source, "rb").read()).hexdigest()
        prov.append(f"input: {source}  sha256={h}")
    prov.append("cell = mean over masks of 100 (MSE / MSE_reference - 1); colour clipped to [-50, +100]")
    for sf, col in zip(sfs, panels):
        sf.suptitle(ROW_TITLE[col], x=0.0, ha="left", fontsize=9.5)
        axs = sf.subplots(1, len(procs), sharey=True, squeeze=False,
                          gridspec_kw={"width_ratios": [len(gaps[p]) for p in procs]})[0]
        im = None
        for ax, proc in zip(axs, procs):
            g = agg[agg["process"] == proc]
            gp = gaps[proc]
            Z = np.full((len(sizes), len(gp)), np.nan)
            for _, r in g.iterrows():
                Z[sizes.index(r["size"]), gp.index(r["gap_h"])] = r[col]
            im = ax.imshow(np.clip(Z, -50, 100), origin="lower", aspect="auto", cmap=cmap, norm=norm)
            for (yy, xx), v in np.ndenumerate(Z):
                if np.isfinite(v):
                    rgba = cmap(norm(float(np.clip(v, -50, 100))))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(xx, yy, _minus(f"{v:+.0f}") if round(v) != 0 else "0", ha="center", va="center",
                            fontsize=CELL_PT, color="white" if lum < 0.5 else "#272727")
            ax.set_xticks(range(len(gp)))
            ax.set_xticklabels([f"{x:.2g}" for x in gp])
            ax.set_yticks(range(len(sizes)))
            ax.set_yticklabels([_minus(f"{s_:+g}") if s_ else "0" for s_ in sizes])
            ax.tick_params(axis="y", labelleft=(proc == procs[0]))
            ax.set_xlabel("mean feedback interval (h)")
            if proc == procs[0]:
                ax.set_ylabel(ylab)
            ax.set_title(PROC_NAME[proc], fontsize=9)
            prov.append(f"\n[{ROW_TITLE[col]}] {PROC_NAME[proc]}: rows = {ylab.replace(chr(10), ' ')} {[float(s_) for s_ in sizes]}, "
                        f"columns = mean interval h {[round(float(x), 2) for x in gp]}")
            for yy, s_ in enumerate(sizes):
                prov.append(f"  m={s_:+g}: " + " ".join("nan" if not np.isfinite(v) else f"{v:+.2f}" for v in Z[yy]))
        cb = sf.colorbar(im, ax=list(axs), shrink=0.95, aspect=18, pad=0.015)
        cb.set_label("MSE change (%)", fontsize=9)
        cb.ax.tick_params(labelsize=8.5)
        cb.ax.set_yticks([-50, -25, 0, 50, 100])
        cb.ax.set_yticklabels([_minus(t) for t in ["-50", "-25", "0", "+50", "≥+100"]])
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    with open(path + ".txt", "w") as f:
        f.write("\n".join(prov) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+")
    ap.add_argument("--from-csv", metavar="DIR",
                    help="only redraw the figures from DIR/regime_<scenario>.csv (numbers unchanged)")
    ap.add_argument("--width-pt", type=float, default=SI_TEXTWIDTH_PT, help="printed width in TeX pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["gain_step", "gain_drift", "bias_step"])
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--winner", action="store_true",
                    help="also draw the categorical map (best updating arm vs best static + EMA, which mixes the "
                         "effect of re-selecting the PLS components with that of updating)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.from_csv:
        for scen in a.scenarios:
            src = os.path.join(a.from_csv, f"regime_{scen}.csv")
            if os.path.exists(src):
                figure(pd.read_csv(src), scen, os.path.join(a.out, f"regime_{scen}"), a.width_pt, source=src)
                print(f"drew regime_{scen} from {src}")
        return
    if not a.rows:
        ap.error("--rows is required unless --from-csv is given")
    for scen in a.scenarios:
        sc = load(a.rows, scen)
        pm = per_mask(sc)
        if pm.empty:
            continue
        agg, sym = aggregate(pm)
        pm.to_csv(os.path.join(a.out, f"regime_{scen}_by_mask.csv"), index=False)
        agg.to_csv(os.path.join(a.out, f"regime_{scen}.csv"), index=False)
        if not sym.empty:
            sym.to_csv(os.path.join(a.out, f"regime_{scen}_symmetric.csv"), index=False)
        qf = quad_fit(pm)
        if not qf.empty:
            qf.to_csv(os.path.join(a.out, f"regime_{scen}_quadfit.csv"), index=False)
            print(f"\n### {scen}: excess = a m + b m^2 (% of EMA's unperturbed MSE)")
            print(qf.round(2).to_string(index=False))
        cols = ["process", "density", "size", "gap_h", "zoh_frac", "n_masks", "sel_pure", "sel_dual",
                "sel_dual_min", "sel_dual_max", "sel_dual_wins", "upd_dual", "upd_dual_min", "upd_dual_max",
                "frz_vs_ema", "exc_ema", "exc_sel_pure", "exc_sel_dual"]
        print(f"\n### {scen}")
        print(agg[cols].round(2).to_string(index=False))
        be = breakeven(agg)
        if not be.empty:
            be.to_csv(os.path.join(a.out, f"regime_{scen}_breakeven.csv"), index=False)
            print(f"\n### {scen}: |m| at which the arm starts to beat its reference (0 = already at m = 0)")
            print(be.round(2).to_string(index=False))
        if not a.no_fig:
            figure(agg, scen, os.path.join(a.out, f"regime_{scen}"), a.width_pt)
            if a.winner and agg["frz_vs_ema"].notna().any():
                winner_figure(agg, scen, os.path.join(a.out, f"regime_{scen}_winner"))


if __name__ == "__main__":
    main()
