#!/usr/bin/env python3
"""OBL-story manuscript figures (2026-06-24 re-baseline; runner fixed 2026-07-02).

Generates the four figures the manuscript actually \\includegraphics's, all
from the canonical sparse-lab CSVs. NO persistence curve, no k*, no decay.

  1. H1_spread_collapse.pdf   -- static->deployed dumbbell, 17 valid bases per
     process, with min-max seed whiskers; wide static spread collapses to a
     narrow band (+ Qin 0.880 line).
  2. fig_sparsity_strip.pdf   -- FCC per-retention box+strip (one dot per base),
     deployed vs static, fanning out as feedback gets sparser.
  3. fs_comparison_spread.pdf -- FE ablation: static R^2 moves with lag depth,
     base+correction stays flat.
  4. fig_alpha_weights.pdf    -- measured adaptive measurement-update weight vs
     laboratory feedback density (replaces the synthetic theory schematic).

Archive-only functions kept but NOT run: fig_qin_reproduction (merged into
fig 1 as the dashed reference line), fig_sparsity_map (line-plot superseded by
the strip; its PDF is an orphan no .tex includes).

Run from soft-sensor/:  python3 src/make_obl_figures.py
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parents[1] / ".cache"
(CACHE / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (apply_cep_style, palette_for, CEP_PALETTE,
                          FIG_TWO_PANEL, FIG_PAGE_WIDE, FIG_SINGLE_COL)

apply_cep_style()

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sparse_lab"
# release: generated figures go to $CEP_PAPER_DIR/figures (default: paper/ in the repository)
FIGDIR = Path(os.environ.get("CEP_PAPER_DIR", Path(__file__).resolve().parents[1] / "paper")) / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

STATIC_C = "#6D7A88"   # static x->y (muted)
DEPLOY_C = "#D7301F"   # base+correction (red-orange, "proposed")
GAIN_C = "#E8EEF5"     # gain band fill

CLASSICAL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS",
             "RandomForest", "XGBoost", "HistGBDT", "ExtraTrees"]
NEURAL = ["KSF-Net", "DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer",
          "LSTM", "BiLSTM", "GRU"]


def _by_method():
    s = pd.read_csv(RESULTS / "recursion_gain_summary.csv")
    return s[s["view"] == "by_method"].copy()


def _by_sparsity():
    s = pd.read_csv(RESULTS / "recursion_gain_summary.csv")
    s = s[s["view"] == "by_sparsity"].copy()
    s["ret"] = s["base_model"].astype(float)
    return s


_RAW_CSVS = {
    "FCC": ["fcc_sparse_lab_classical.csv", "fcc_sparse_lab_deep.csv"],
    "Dow": ["dow_real_cadence_classical.csv", "dow_real_cadence_deep.csv"],
}
_MIN_LABELS = 200   # analyze_recursion_gain.py starvation cut, replicated read-only


def _per_seed_by_method():
    """Per-(base_model, seed) static/deployed R^2 from the four raw sweep CSVs,
    replicating the exact aggregation behind recursion_gain_summary.csv
    (mode = ema_adaptive, label-starved cells excluded; Dow = the single real-
    cadence cell per seed, FCC = per-seed mean over the 8 retention levels).
    Read-only: no CSV is written or modified."""
    out = {}
    for ds, paths in _RAW_CSVS.items():
        frames = []
        for p in paths:
            d = pd.read_csv(RESULTS / p)
            d = d[(d["mode"] == "ema_adaptive") & (d["n_train_labels"] >= _MIN_LABELS)]
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        out[ds] = df.groupby(["base_model", "seed"]).agg(
            base=("base_test_r2", "mean"), arrc=("arrc_r2", "mean")).reset_index()
    return out


def _probe_per_seed(bm, per_seed):
    """Self-probe: recomputed per-base seed-means must reproduce what the
    figure plots from recursion_gain_summary.csv (rounded to 3 dp there), and
    the deterministic Dow classical bases must have ~zero whisker width."""
    max_diff = 0.0
    for ds in ["Dow", "FCC"]:
        summ = bm[bm["dataset"] == ds].set_index("base_model")
        mean = per_seed[ds].groupby("base_model")[["base", "arrc"]].mean()
        for b in summ.index:
            for col in ("base", "arrc"):
                max_diff = max(max_diff, abs(round(mean.loc[b, col], 3) - summ.loc[b, col]))
    print(f"[probe] per-base seed-means vs recursion_gain_summary: max |diff| = {max_diff:.2e}")
    if max_diff > 1e-6:
        raise SystemExit("[probe FAIL] recomputed seed-means do not match summary")
    dow = per_seed["Dow"].groupby("base_model")[["base", "arrc"]].agg(lambda s: s.max() - s.min())
    for b in ("Ridge", "ElasticNet", "HistGBDT"):
        w = float(dow.loc[b].max())
        print(f"[probe] Dow {b} whisker width = {w:.6f}")
        if w >= 0.001:
            raise SystemExit(f"[probe FAIL] Dow {b} whisker width {w} >= 0.001")


# ---------------------------------------------------------------------------
def fig_spread_collapse():
    bm = _by_method()
    per_seed = _per_seed_by_method()
    _probe_per_seed(bm, per_seed)
    # sharex=False (2026-07-14): Dow needs the negative static tail,
    # FCC clusters in [0.2, 1.0] -- one shared scale left panel (b) mostly blank.
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 7.4), sharex=False)
    h_static = h_dep = None
    for k, (ax, ds) in enumerate(zip(axes, ["Dow", "FCC"])):
        sub = bm[bm["dataset"] == ds]
        sub = sub[sub["base"] >= 0]                 # 17 valid bases
        sub = sub.sort_values("base")
        y = np.arange(len(sub))
        ps = per_seed[ds]
        psv = ps[ps["base_model"].isin(sub["base_model"])]
        pxlo = float(psv[["base", "arrc"]].min().min()) - 0.03
        pxhi = float(psv[["base", "arrc"]].max().max()) + 0.03
        for yi, (_, r) in zip(y, sub.iterrows()):
            ax.plot([r["base"], r["arrc"]], [yi, yi], color=STATIC_C, lw=1.0, zorder=1)
            # min-max whiskers across the 3 seeds, under the markers
            sw = ps[ps["base_model"] == r["base_model"]]
            for col, c in (("base", STATIC_C), ("arrc", DEPLOY_C)):
                ax.plot([sw[col].min(), sw[col].max()], [yi, yi], color=c,
                        lw=0.8, marker="|", ms=2.5, mew=0.8, zorder=1.5,
                        solid_capstyle="butt")
        # static = OPEN circle, deployed = FILLED circle: distinguishable in
        # grayscale print, not by hue alone (2026-07-02 figure review).
        h_static = ax.scatter(sub["base"], y, s=24, facecolors="white",
                              edgecolors=STATIC_C, linewidths=1.1, zorder=2,
                              label="static inferential")
        h_dep = ax.scatter(sub["arrc"], y, s=26, color=DEPLOY_C, zorder=3,
                           label="base + correction")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["base_model"], fontsize=7.5)
        ax.set_title(ds, fontweight="bold", fontsize=9)
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.text(0.02, 1.02, f"({'ab'[k]})", transform=ax.transAxes,
                fontweight="bold", va="bottom", ha="left")
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
        # Qin 0.880 reference line removed 2026-07-14: it sat
        # on a different assay identification (near-hourly), inviting exactly
        # the not-like-for-like visual comparison §4.2 disclaims; the number
        # and the identification bridge live in §4.2 / supp S8.
        ax.set_xlim(pxlo, pxhi)          # per-panel scale, covers seed whiskers
        ax.set_xlabel("test $R^{2}$", fontsize=8)
    fig.legend(handles=[h_static, h_dep], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = FIGDIR / "H1_spread_collapse.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] {out.name}")


# ---------------------------------------------------------------------------
def fig_qin_reproduction():
    bm = _by_method()
    fig, ax = plt.subplots(figsize=FIG_SINGLE_COL)
    # shaded band where the corrected models cluster
    valid = bm[bm["base"] >= 0]
    ax.axhspan(float(valid["arrc"].min()), float(valid["arrc"].max()),
               color=GAIN_C, zorder=0)
    ax.plot([-0.1, 1.0], [-0.1, 1.0], color="#BBBBBB", lw=0.8, ls="--", zorder=1)
    style = {"Dow": dict(marker="o", facecolor=DEPLOY_C, edgecolor=DEPLOY_C, alpha=0.80),
             "FCC": dict(marker="s", facecolor="none", edgecolor=CEP_PALETTE["Ridge"])}
    for ds in ["Dow", "FCC"]:
        sub = bm[(bm["dataset"] == ds) & (bm["base"] >= 0)]
        ax.scatter(sub["base"], sub["arrc"], s=20, linewidths=1.0, label=ds,
                   zorder=3, **style[ds])
    # Qin PLS+OBL anchor (literature reference): static Q2=0.508 -> deployed 0.880
    ax.scatter([0.508], [0.880], marker="*", s=120, color=CEP_PALETTE["HistGBDT"],
               edgecolor="#7a5600", linewidths=0.4, zorder=4)
    ax.annotate("Qin (2021)\nPLS+OBL", (0.508, 0.880), xytext=(0.24, 0.58),
                color="#7a5600",
                arrowprops=dict(arrowstyle="->", color="#7a5600", lw=0.6))
    ax.set_xlabel("static $x\\rightarrow y$ $R^{2}$")
    ax.set_ylabel("base + correction $R^{2}$")
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = FIGDIR / "fig_qin_reproduction.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] {out.name}")


# ---------------------------------------------------------------------------
def fig_sparsity_map():
    bs = _by_sparsity()
    fcc = bs[bs["dataset"] == "FCC"].sort_values("ret")
    x = fcc["ret"].values
    fig, ax = plt.subplots(figsize=FIG_PAGE_WIDE)
    ax.fill_between(x, fcc["base"], fcc["arrc"], color=GAIN_C, zorder=0,
                    label="correction gain")
    ax.plot(x, fcc["arrc"], "-o", color=DEPLOY_C, ms=4, label="base + correction")
    ax.plot(x, fcc["base"], "-s", color=STATIC_C, ms=4, label="static base")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" if v >= 1 else f"{v:g}%" for v in x])
    ax.set_xlabel("laboratory retention (% of steps labelled; sparser $\\rightarrow$)")
    ax.set_ylabel("FCC test $R^{2}$")
    ax.invert_xaxis()                 # sparser to the right
    ax.set_ylim(0.2, 1.02)
    ax.legend(loc="upper right")      # empty corner (deployed curve drops to ~0.76 there)
    fig.tight_layout()
    out = FIGDIR / "fig_sparsity_map.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] {out.name}")


# ---------------------------------------------------------------------------
def fig_fe_ablation():
    fe = pd.read_csv(RESULTS / "dow_fe_ablation.csv")
    stable = ["ElasticNet", "HistGBDT", "XGBoost", "RandomForest"]
    # Wong colorblind-safe subset, consistent with the manuscript palette
    fe_colors = {"ElasticNet": CEP_PALETTE["Ridge"], "HistGBDT": CEP_PALETTE["HistGBDT"],
                 "XGBoost": CEP_PALETTE["KSF-Net"], "RandomForest": CEP_PALETTE["PatchTST"]}
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 4.2), sharex=True)  # single-column, stacked
    lags = [0, 1, 5]
    # distinct marker per model so the four series survive grayscale print
    fe_markers = {"ElasticNet": "o", "HistGBDT": "s", "XGBoost": "^", "RandomForest": "D"}
    for m in stable:
        sub = fe[fe["model"] == m].sort_values("n_lags")
        c = fe_colors[m]
        mk = fe_markers[m]
        axes[0].plot(sub["n_lags"], sub["base"], "-", marker=mk, ms=4, color=c, label=m)
        axes[1].plot(sub["n_lags"], sub["arrc"], "-", marker=mk, ms=4, color=c, label=m)
    axes[0].set_title("static inferential", fontweight="bold", fontsize=9)
    axes[1].set_title("base + correction", fontweight="bold", fontsize=9)
    for k, ax in enumerate(axes):
        ax.set_ylabel("Dow test $R^{2}$")
        ax.text(0.02, 1.02, f"({'ab'[k]})", transform=ax.transAxes,
                fontweight="bold", va="bottom", ha="left")
    axes[0].set_ylim(0.0, 1.0)
    # (b) zoomed: on a shared 0-1 axis the four corrected series coincide into
    # one line and carry no information; the enlarged scale (noted in the
    # caption) shows the small ordering while staying visibly flatter than (a).
    axes[1].set_ylim(0.60, 0.85)
    axes[-1].set_xticks(lags)
    axes[-1].set_xlabel("lag depth $n_{\\mathrm{lags}}$")
    axes[1].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    out = FIGDIR / "fs_comparison_spread.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] {out.name}")


def fig_sparsity_strip():
    """Per-retention STRIP plot: one dot per valid base model (mean over
    seeds) for deployed (red) and static (grey) R^2, with a median bar and a
    faint median trend. A violin would over-smooth n=17 models (KDE tails run
    past the data), so individual points are shown -- the dots map one-to-one
    to the base models, and the deployed dots visibly fan out as feedback
    gets sparser."""
    from matplotlib.lines import Line2D
    rng = np.random.RandomState(0)
    rets = [50, 30, 20, 10, 5, 3, 2, 1]
    fr = pd.read_csv(RESULTS / "fcc_sparse_lab_classical.csv")
    fd = pd.read_csv(RESULTS / "fcc_sparse_lab_deep.csv")
    df = pd.concat([fr, fd], ignore_index=True)
    df = df[df["mode"] == "ema_adaptive"]
    df = df[df["base_model"] != "KSF-Net"]   # FCC-broken base, excluded from the valid spread
    x = np.arange(len(rets))
    fig, ax = plt.subplots(figsize=FIG_PAGE_WIDE)
    dep_all = [df[df["param"] == float(r)].groupby("base_model")["arrc_r2"].mean().values for r in rets]
    sta_all = [df[df["param"] == float(r)].groupby("base_model")["base_test_r2"].mean().values for r in rets]

    def _box(data, pos, color):
        bp = ax.boxplot(data, positions=pos, widths=0.26, patch_artist=True,
                        showfliers=False, whis=(0, 100), zorder=2)
        for p in bp["boxes"]:
            p.set_facecolor(color); p.set_alpha(0.22); p.set_edgecolor(color); p.set_linewidth(0.6)
        for m in bp["medians"]:
            m.set_color(color); m.set_linewidth(1.5)
        for el in bp["whiskers"] + bp["caps"]:
            el.set_color(color); el.set_linewidth(0.6)

    _box(sta_all, x - 0.18, STATIC_C)
    _box(dep_all, x + 0.18, DEPLOY_C)
    for i in range(len(rets)):
        # deployed = filled, static = open circles (grayscale-robust pairing)
        ax.scatter(x[i] + 0.18 + rng.uniform(-0.06, 0.06, dep_all[i].size), dep_all[i], s=11,
                   color=DEPLOY_C, alpha=0.9, edgecolor="white", linewidths=0.3, zorder=3)
        ax.scatter(x[i] - 0.18 + rng.uniform(-0.06, 0.06, sta_all[i].size), sta_all[i], s=12,
                   facecolors="white", edgecolors=STATIC_C, linewidths=0.7, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}%" for r in rets])
    ax.set_xlabel("laboratory retention (% of steps labelled; sparser $\\rightarrow$)")
    ax.set_ylabel("FCC test $R^{2}$")
    ax.set_ylim(0.1, 1.02)
    ax.set_xlim(-0.6, len(rets) - 0.4)
    ax.grid(axis="y")
    # legend in the permanently-empty gap between the deployed (top) and static
    # (bottom) bands, not at lower-left where sparse-retention static dots land
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=DEPLOY_C, label="base + correction"),
                       Line2D([], [], marker="o", ls="none", markerfacecolor="white",
                              markeredgecolor=STATIC_C, color=STATIC_C, label="static base")],
              loc="center left", bbox_to_anchor=(0.01, 0.66))
    fig.tight_layout()
    out = FIGDIR / "fig_sparsity_strip.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"[fig] {out.name}")


def fig_alpha_weights():
    """MEASURED adaptive measurement-update weight vs laboratory feedback
    density (replaces the earlier synthetic schematic). FCC series = mean
    selected EMA weight over the 17 valid bases x 3 seeds per retention
    level; Dow reference = mean over the 17 valid Dow bases x 3 seeds at the
    real laboratory cadence, drawn as a dashed horizontal line. Same axis
    direction as fig_sparsity_strip (sparser to the right)."""
    rets = [50, 30, 20, 10, 5, 3, 2, 1]
    fcc = pd.concat([pd.read_csv(RESULTS / "fcc_sparse_lab_classical.csv"),
                     pd.read_csv(RESULTS / "fcc_sparse_lab_deep.csv")],
                    ignore_index=True)
    fcc = fcc[(fcc["mode"] == "ema_adaptive") & (fcc["base_model"] != "KSF-Net")]
    alpha = [float(fcc[fcc["param"] == float(r)]["ema_alpha"].mean()) for r in rets]
    dow = pd.concat([pd.read_csv(RESULTS / "dow_real_cadence_classical.csv"),
                     pd.read_csv(RESULTS / "dow_real_cadence_deep.csv")],
                    ignore_index=True)
    dow = dow[(dow["mode"] == "ema_adaptive") & (dow["base_model"] != "iTransformer")]
    dow_alpha = float(dow["ema_alpha"].mean())
    # self-probe against the harness anchors (clean assay data, 2026-07-11:
    # AlphaFccDense 0.95, AlphaFccSparsest 0.78, AlphaDowMeanWeight 0.51 --
    # the Dow gain left the grid top once the fake hourly feedback was removed)
    probes = [("FCC @ 50%", alpha[rets.index(50)], 0.95),
              ("FCC @ 1%", alpha[rets.index(1)], 0.78),
              ("Dow mean", dow_alpha, 0.51)]
    for lab, got, exp in probes:
        print(f"[probe] alpha {lab}: {got:.4f} (expected ~{exp})")
        if abs(got - exp) > 0.015:
            raise SystemExit(f"[probe FAIL] alpha {lab} = {got:.4f} deviates from {exp} by > 0.015")
    x = np.arange(len(rets))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))   # single-column, like the schematic it replaces
    ax.axhline(dow_alpha, ls="--", lw=1.0, color=CEP_PALETTE["comparison"], zorder=1)
    ax.text(x[-1] + 0.35, dow_alpha + 0.012, "Dow (reconstructed cadence)",
            ha="right", va="bottom", fontsize=7.5, color=CEP_PALETTE["comparison"])
    ax.plot(x, alpha, "-o", color=DEPLOY_C, ms=4, zorder=3)
    ax.annotate("FCC", (x[1], alpha[1]), xytext=(x[1], alpha[1] + 0.025),
                ha="center", fontsize=7.5, color=DEPLOY_C)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}%" for r in rets])
    ax.set_xlim(-0.6, len(rets) - 0.4)
    ax.set_xlabel("laboratory retention (% of steps labelled; sparser $\\rightarrow$)")
    ax.set_ylabel("adaptive smoothing weight")
    ax.set_ylim(0.40, 1.00)
    fig.tight_layout()
    out = FIGDIR / "fig_alpha_weights.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] {out.name}")


if __name__ == "__main__":
    # ALL manuscript figures (a prior revision of this block silently missed
    # one; keep every \includegraphics'd figure listed here explicitly):
    fig_spread_collapse()   # H1_spread_collapse.pdf (+ seed whiskers)
    fig_sparsity_strip()    # fig_sparsity_strip.pdf
    fig_fe_ablation()       # fs_comparison_spread.pdf
    fig_alpha_weights()     # fig_alpha_weights.pdf (replaces fig_theory_schematic)
    # fig_qin_reproduction()  # merged into fig_spread_collapse (Qin reference line)
    # fig_sparsity_map()      # superseded by fig_sparsity_strip (the figure the paper includes)
    print("done.")
