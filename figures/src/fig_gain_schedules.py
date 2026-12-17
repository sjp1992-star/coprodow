#!/usr/bin/env python3
"""Figure 6 (fig_gain_schedules): gain schedules govern robustness.

  (a), (d) Dow HistGBDT seed-42 per-assay trace written by make_dow_trace.py with the pipeline's own functions
           (it needs the Dow data; the trace holds assay values and is not redistributed).
  (b) Table 5: deployed R2 range per rule over the valid bases (RuleLo / RuleHi / RuleBand / RuleMean macros,
      from the result CSVs of all seven corrector modes); single values: constant-gain OBL (Dow: HistGBDT, from
      dow_18models_rules_persistence.csv; FCC: mean of the classical bases on the canonical masks, from the revision
      macros) and persistence (Dow: the canonical cells; FCC: mean over the 8 levels on the canonical masks).
  (c) update gain of the decreasing schedule and of the constant gains (alpha-hat of Fig. 5d, fixed-alpha EMA).

    python fig_gain_schedules.py <out dir> [--bundle DIR] [--fcc-deep CSV] [--dow-deep CSV] [--trace CSV] [--final]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import cep_figstyle as cs  # noqa: E402
import figdata as fd  # noqa: E402

import matplotlib as mpl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EMA, CONST, FAIL, PRE = cs.EMA, cs.CONST, cs.FAIL, cs.ORANGE
STATIC_C = "#C8C8C8"
COL = {"ema": EMA, "const": CONST, "fail": FAIL, "single": PRE}
MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
TCAL = "Training-calibrated EMA"
# rows of panel (b), top to bottom: label, kind, source (corrector mode, or a single value key)
RULES = [(TCAL, "ema", "ema_adaptive"),
         (r"OBL, constant $K$ = 0.83", "single", "K0.83"),
         (r"OBL, constant $K$ = 0.74", "single", "K0.74"),
         (r"Fixed-$\alpha$ EMA", "const", "ema"),
         ("AR(1)", "const", "ar1"),
         ("Huber AR(1)", "const", "ar1_huber"),
         ("Naive", "const", "naive"),
         (r"Decreasing $K_n = 1/(n+1)$", "fail", "qin_obl"),
         ("Mean-bias", "fail", "mean_bias"),
         ("Persistence (no model)", "single", "persistence")]
MEAN_MODES = ("ema_adaptive", "qin_obl", "mean_bias")      # open circles: RuleMean macros
FCC_K_MACRO = {"K0.83": "FccConstKEightyThreeSetCanon", "K0.74": "FccConstKSeventyFourSetCanon"}
WINDOW = ("2017-07-03", "2017-07-31")                      # panel (a): a window with persistent static bias
BIAS_WIN, BIAS_MIN = 21, 8                                 # rolling median over 21 assays (~7 days at 3 a day)
YLIM_D = (6.0, 4.7)          # panel (d): -6.0 .. 4.7; the room below the data holds the legend (2 points behind it)
DEFAULT_TRACE = HERE.parent / "private_inputs/dow_trace_HistGBDT_42.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    ap.add_argument("--trace", default=str(DEFAULT_TRACE), help="make_dow_trace.py output (CSV; .json beside it)")
    ap.add_argument("--revision-numbers", default=str(fd.DEFAULT_REVNUM), help="revision macros (revision_numbers.json)")
    ap.add_argument("--final", action="store_true", help="refuse to draw while a value is still TBD")
    a = ap.parse_args()
    src = fd.sources(a)

    # ---------------- data ----------------
    c = fd.cells(src, modes=MODES)
    rb = fd.rule_bands(c)
    c1 = c[c["mode"] == fd.MODE]
    t4 = fd.per_retention(c1)
    pb = fd.per_base(c1)
    dv = c1[(c1.process == "Dow") & fd._valid_unrounded(c1)]
    alpha_dense, alpha_dow = float(t4.alpha.iloc[0]), float(dv.alpha.mean())
    alpha_fixed = c[c["mode"] == "ema"].alpha.unique()
    if len(alpha_fixed) != 1:
        raise SystemExit(f"fixed-alpha EMA weight not unique: {alpha_fixed}")
    alpha_fixed = float(alpha_fixed[0])
    hgb = fd.dow_rules_csv(src)
    single = {("Dow", "K0.83"): float(hgb["K0.83"]), ("Dow", "K0.74"): float(hgb["K0.74"]),
              ("Dow", "persistence"): float(fd.persistence(c1, "Dow").iloc[0]),
              ("FCC", "persistence"): float(fd.persistence(c1, "FCC").mean())}
    tbd = []
    for k, macro in FCC_K_MACRO.items():
        v = fd.revision_macro(a.revision_numbers, macro)
        if v is None:
            tbd.append(macro)
        single[("FCC", k)] = v
    if tbd and a.final:
        raise SystemExit(f"still TBD in {a.revision_numbers}: {tbd}")
    trace_path = Path(a.trace)
    if not trace_path.exists():
        raise SystemExit(f"{trace_path} missing: run make_dow_trace.py first (private: holds Dow assay values)")
    F = pd.read_csv(trace_path, parse_dates=["datetime"])
    meta = json.loads(trace_path.with_suffix(".json").read_text())
    d = F[(F.datetime >= WINDOW[0]) & (F.datetime < WINDOW[1])].reset_index(drop=True)

    # ---------------- figure ----------------
    cs.apply()
    fig = cs.figure(height_in=8.3)
    gs0 = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.75, 1.25], hspace=0.55, left=0.1, right=0.98, top=0.95,
                           bottom=0.07)

    # (a) time-series window
    seg = (d.feedback_age_h > 24).cumsum()                     # break the lines across shutdown gaps
    rm = lambda col: float(np.sqrt(np.mean((d[col] - d.y_lab) ** 2)))     # noqa: E731
    subA = gs0[0].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
    axA = fig.add_subplot(subA[0]); axD = fig.add_subplot(subA[1], sharex=axA)
    for _, g in d.groupby(seg):
        axA.plot(g.datetime, g.y_static, color=STATIC_C, lw=2.6)
        axA.plot(g.datetime, g.y_obl, color=FAIL, lw=1.4)
        axA.plot(g.datetime, g.y_ema, color=EMA, lw=1.6)
        axD.plot(g.datetime, g.delta_obl, color=FAIL, lw=1.4)
        axD.plot(g.datetime, g.delta_ema, color=EMA, lw=1.6)
    axA.scatter(d.datetime, d.y_lab, s=13, color=cs.INK, zorder=4)
    h = [Line2D([], [], marker="o", ls="", color=cs.INK, ms=4, label="Lab assay"),
         Line2D([], [], color=STATIC_C, lw=2.6, label=f"Static  (RMSE {rm('y_static'):.2f})"),
         Line2D([], [], color=FAIL, lw=1.4, label=f"Decreasing gain 1/(n+1)  ({rm('y_obl'):.2f})"),
         Line2D([], [], color=EMA, lw=1.6, label=f"{TCAL}  ({rm('y_ema'):.2f})")]
    axA.legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, handlelength=1.4,
               columnspacing=1.0)
    axA.set_ylabel("Impurity"); plt_hide = axA.get_xticklabels()
    for t in plt_hide:
        t.set_visible(False)
    axD.axhline(0, color=cs.LGREY, lw=0.8)
    n0, g0 = int(d.n_returned.iloc[0]), float(d.gain_obl.iloc[0])
    axD.text(0.01, 0.97, f"Gain $1/(n+1)$ = {g0:.4f} after {n0} returns", transform=axD.transAxes, ha="left",
             va="top", fontsize=8.5, color=FAIL)
    axA.text(0.995, 0.04, f"Dow validation, {meta['base_model']} base", transform=axA.transAxes, ha="right",
             va="bottom", fontsize=8.5, color=cs.GREY)
    axD.set_ylabel(r"Correction $\Delta$")
    axD.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b %d"))
    axD.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=[3, 10, 17, 24, 31]))

    # (b) deployed range per correction rule
    sub = gs0[1].subgridspec(1, 3, wspace=0.08, width_ratios=[0.62, 1.25, 1])
    n = len(RULES)
    ys = np.arange(n)[::-1].astype(float); ys[7:] -= 0.5; ys[9:] -= 0.5   # gaps before failing rules, persistence
    axes_b = []
    for k, (proc, xlim, ticks) in enumerate([("Dow", (-0.3, 0.86), [-0.2, 0, 0.2, 0.4, 0.6, 0.8]),
                                             ("FCC", (0.38, 1.0), [0.4, 0.6, 0.8, 1.0])]):
        ax = fig.add_subplot(sub[0, k + 1]); axes_b.append(ax)
        ref = rb.loc[(proc, "ema_adaptive")]
        ax.axvspan(ref.lo, ref.hi, color="#E3EAF4", lw=0, zorder=0)
        for y, (lab, kind, key) in zip(ys, RULES):
            col = COL[kind]
            if kind == "single":
                v = single.get((proc, key))
                if v is None:
                    ax.text(xlim[1] - 0.01, y, "TBD", va="center", ha="right", fontsize=8, color=cs.GREY,
                            style="italic")
                    continue
                ax.scatter(v, y, s=34, marker="D", color=col, zorder=3)
                ax.text(v - 0.02, y, f"{v:.3f}", va="center", ha="right", fontsize=8, color=col)
                continue
            r = rb.loc[(proc, key)]
            if r.lo < xlim[0] or r.hi > xlim[1]:
                raise SystemExit(f"{proc} {key}: range {r.lo}-{r.hi} outside the axis {xlim}")
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=5 if kind == "ema" else 4, solid_capstyle="butt", zorder=2)
            ax.text(r.hi + 0.012, y, f"{r.band:.3f}", va="center", fontsize=8.5, color=col,
                    fontweight="bold" if kind != "const" else "normal")
            if key in MEAN_MODES:
                ax.scatter(r["mean"], y, s=30, facecolor="white", edgecolor=col, lw=1.4, zorder=3)
        de, ea = rb.loc[(proc, "qin_obl"), "mean"], rb.loc[(proc, "ema_adaptive"), "mean"]
        dy = ys[7]
        ax.annotate("", xy=(de, dy + 0.42), xytext=(ea, dy + 0.42),
                    arrowprops=dict(arrowstyle="->", color=FAIL, lw=1.0, shrinkA=0, shrinkB=0))
        ax.text((de + ea) / 2, dy + 0.55, f"mean {de - ea:+.2f}".replace("-", "−"), ha="center", va="bottom",
                fontsize=8.5, color=FAIL, fontweight="bold")
        ax.set_xlim(*xlim); ax.set_xticks(ticks); ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
        ax.set_xlabel(r"Deployed test $R^2$ (range over valid bases)" if k == 0 else r"Deployed test $R^2$")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        if k == 0:
            ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in RULES])
            for t, (lab, kind, key) in zip(ax.get_yticklabels(), RULES):
                t.set_color(COL[kind] if kind in ("ema", "fail") else cs.INK)
                t.set_fontweight("bold" if kind in ("ema", "fail") else "normal")
            ax.text(-0.75, (ys[0] + ys[6]) / 2, "constant /\ntraining-calibrated gain", transform=ax.get_yaxis_transform(),
                    rotation=90, ha="center", va="center", fontsize=8.5, color=cs.GREY, linespacing=1.0)
            ax.text(-0.75, (ys[7] + ys[8]) / 2, "vanishing /\nno recursion", transform=ax.get_yaxis_transform(),
                    rotation=90, ha="center", va="center", fontsize=8.5, color=cs.GREY, linespacing=1.0)
        else:
            ax.set_yticks([])
        ax.set_title(proc, loc="left", fontsize=9.5, fontweight="bold")

    # (c) gain schedules, (d) full validation period
    sub = gs0[2].subgridspec(1, 2, wspace=0.3, width_ratios=[0.82, 1.18])
    axC = ax = fig.add_subplot(sub[0, 0])
    nn = np.arange(1, 1001)
    ax.plot(nn, 1 / (nn + 1), color=FAIL, lw=1.8)
    for v, lab, col, ls in [(alpha_dense, rf"FCC, densest ($\hat\alpha$ = {alpha_dense:.2f})", EMA, "-"),
                            (alpha_dow, rf"Dow ($\hat\alpha$ = {alpha_dow:.2f})", EMA, "-"),
                            (alpha_fixed, rf"fixed $\alpha$ = {alpha_fixed:g}", CONST, (0, (4, 2)))]:
        ax.axhline(v, color=col, lw=1.4, ls=ls)
        ax.text(1000, v + 0.025, lab, fontsize=8.5, color=col, va="bottom", ha="right")
    ax.text(30, 0.1, r"$K_n = 1/(n+1)\ \to\ 0$", color=FAIL, fontsize=9, fontweight="bold", va="bottom")
    ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 1.08)
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.minorticks_off()
    ax.set_xlabel("Returned labels, n"); ax.set_ylabel("Update gain")
    ax.set_title("Gain schedule", loc="left", fontsize=9.5, fontweight="bold")

    axE = ax = fig.add_subplot(sub[0, 1])
    res = F.y_lab - F.y_static
    bias = res.rolling(BIAS_WIN, center=True, min_periods=BIAS_MIN).median()
    nr = F.n_returned.values
    w = d.n_returned
    ax.axvspan(w.min(), w.max(), color="#F1F1F1", lw=0, zorder=0)
    ax.text((w.min() + w.max()) / 2, 0.97, "window in (a)", fontsize=8, color=cs.GREY, ha="center", va="top",
            transform=ax.get_xaxis_transform())
    ax.scatter(nr, res, s=4, color=cs.LGREY, lw=0, zorder=1)
    ax.plot(nr, F.delta_ema, color=EMA, lw=0.8, alpha=0.85, zorder=2)
    ax.plot(nr, bias, color=cs.INK, lw=1.2, ls=(0, (3, 1.5)), zorder=3)
    ax.plot(nr, F.delta_obl, color=FAIL, lw=1.8, zorder=4)
    r2 = meta["r2"]
    hh = [Line2D([], [], color=cs.INK, lw=1.2, ls=(0, (3, 1.5)), label="local bias (7-day median residual)"),
          Line2D([], [], color=EMA, lw=1.2, label=f"training-calibrated EMA $\\Delta$  ($R^2$ = {r2['ema']:.3f})"),
          Line2D([], [], color=FAIL, lw=1.8, label=f"decreasing-gain $\\Delta$  ($R^2$ = {r2['obl']:.3f})"),
          Line2D([], [], marker="o", ls="", color=cs.LGREY, ms=3, label=f"static residual  ($R^2$ = {r2['static']:.3f})")]
    ax.legend(handles=hh, loc="lower left", fontsize=8, handlelength=1.6, labelspacing=0.25, borderpad=0.3,
              frameon=True, framealpha=0.92, edgecolor="none", facecolor="white", borderaxespad=0.2)
    # every point inside the axes
    lo = float(np.nanmin([res.min(), F.delta_ema.min(), F.delta_obl.min()]))
    hi = float(np.nanmax([res.max(), F.delta_ema.max(), F.delta_obl.max()]))
    if lo < -YLIM_D[0] + 0.1 or hi > YLIM_D[1] - 0.25:
        raise SystemExit(f"panel d: data {lo:.2f}..{hi:.2f} outside the axis range {YLIM_D}")
    ax.set_xlim(0, nr.max()); ax.set_ylim(-YLIM_D[0], YLIM_D[1]); ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("Returned labels, n"); ax.set_ylabel(r"Residual / correction $\Delta$")
    ax.set_title("Full Dow validation period", loc="left", fontsize=9.5, fontweight="bold")

    cs.fit_gridspec(fig, gs0, pad_in=0.03, top_reserve_in=0.0)
    for ax, s in [(axA, "a"), (axes_b[0], "b"), (axC, "c"), (axE, "d")]:
        if s == "a":
            fig.canvas.draw()
            y = (axA.get_legend().get_window_extent().transformed(fig.transFigure.inverted()).y1
                 - 0.2 / fig.get_size_inches()[1])
            fig.text(0.004, y, s, fontsize=11, fontweight="bold", ha="left", va="bottom")
        else:
            cs.panel_label(fig, ax, s, dx=-0.09, x=0.004 if s in "bc" else None)
    fig.canvas.draw()                                          # data points hidden behind the legend of (d)
    bb = axE.get_legend().get_window_extent()
    xy = axE.transData.transform(np.column_stack([nr, res]))
    hidden = int(np.sum((xy[:, 0] >= bb.x0) & (xy[:, 0] <= bb.x1) & (xy[:, 1] >= bb.y0) & (xy[:, 1] <= bb.y1)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_gain_schedules.pdf")

    import hashlib
    info = [fd.provenance(src, a.tag, fd.SRC_KEYS + ("dow_rules",)),
            f"trace: {trace_path}  sha256={hashlib.sha256(trace_path.read_bytes()).hexdigest()[:16]}  "
            f"({meta.get('produced_by', '?')}; check passed: {meta.get('check_passed')})",
            f"revision numbers: {a.revision_numbers}  "
            f"sha256={hashlib.sha256(Path(a.revision_numbers).read_bytes()).hexdigest()[:16]}",
            "(b) rule bands over valid bases (3-decimal per-base means):",
            rb.round(3).to_string(),
            "(b) single values: " + ", ".join(f"{p} {k} {'TBD' if v is None else f'{v:.3f}'}"
                                               for (p, k), v in single.items()),
            f"(b) mean gap decreasing gain - training-calibrated EMA: Dow "
            f"{rb.loc[('Dow', 'qin_obl'), 'mean'] - rb.loc[('Dow', 'ema_adaptive'), 'mean']:+.3f}, FCC "
            f"{rb.loc[('FCC', 'qin_obl'), 'mean'] - rb.loc[('FCC', 'ema_adaptive'), 'mean']:+.3f}",
            f"(c) alpha: FCC densest {alpha_dense:.3f}, Dow mean {alpha_dow:.3f}, fixed {alpha_fixed:g}",
            f"(a) window {WINDOW[0]} to {WINDOW[1]}: {len(d)} assays; RMSE static {rm('y_static'):.3f}, "
            f"decreasing {rm('y_obl'):.3f}, EMA {rm('y_ema'):.3f}; gain {g0:.4f} after {n0} returns",
            f"(d) R2 over {len(F)} assays: static {r2['static']:.4f}, EMA {r2['ema']:.4f}, decreasing {r2['obl']:.4f}; "
            f"residuals {res.min():.2f} to {res.max():.2f}, all inside the axes; {hidden} behind the legend"]
    if tbd:
        info.append("DRAFT: still TBD, drawn as 'TBD': " + ", ".join(tbd))
    (out / "fig_gain_schedules.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[1:]))


if __name__ == "__main__":
    main()
