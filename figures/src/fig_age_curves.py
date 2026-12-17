#!/usr/bin/env python3
"""Supplementary Figure S1 (fig_age_curves): error against feedback age, FCC and Dow.

Drawn from the age-curve table of the correction-rule analysis (age_curves.csv: time-block bootstrap with the
same blocks for every base, mask and rule, B = 2000, percentile 95% intervals).
  (a,b) RMSE / sigma_y per age bin: per base, the RMSE in the bin over the standard deviation of the base's scored
        targets, then the mean over the nine classical bases.
  (c,d) reduction in MSE relative to persistence, 1 - MSE/MSE_persistence (mean over bases), in %.
  (a,c) FCC, by = pooled_levels: eight retention levels, three masks each.
  (b,d) Dow, process = dow_thin, by = pooled_k1-6: native cadence and thinning k = 2, 3, 4, 6 pooled.  The EMA is
        ema_held (alpha-hat held at its native value), as the caption says; on FCC and at the native Dow cadence
        ema_held equals ema_adaptive (checked below).
  (b,d) also: the training-calibrated EMA at the native Dow cadence alone (process = dow, by = native,
        rule = ema_adaptive) as open diamonds with their 95% intervals, so that the native-cadence numbers quoted
        in Section 4 can be found in the figure.  They sit 0.08 decade right of the bin centre so as not
        to hide the pooled curves; every one stays inside its bin.  Bars beyond the axis are cut at the frame.
Age bins: edges 0, 0.25, 0.5, ..., 128 h and an open last bin.  The bin of steps scored before any value has
returned is not drawn (its share is in the .txt).  Points sit at the geometric bin midpoints (open bins use
[hi/2, hi] and [lo, 2 lo]).  Bins holding less than 1% of the scored steps are shaded and labelled.
Values below the axis of (c,d) are drawn as triangles on the axis.  Shading: 95% intervals of the persistence and
EMA curves in (a,b), of the two EMA curves in (c,d).

    python fig_age_curves.py <out dir> [--age-csv CSV]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import cep_figstyle as cs  # noqa: E402

import matplotlib as mpl  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# the age-curve table of the correction-rule analysis (the run used for the paper)
AGE_CSV = Path(__file__).resolve().parents[2] / "analysis/correctors/tables/age_curves.csv"
PANELS = {"fcc": ("fcc", "pooled_levels", "FCC, eight retention levels pooled"),
          "dow": ("dow_thin", "pooled_k1-6", "Dow, native and thinned schedules pooled")}
TCAL = "Training-calibrated EMA"
STATIC_C, KAL_C, LOW_C = "#B4B4B4", "#009E73", "#F1F1F1"
# key, csv rule, label, colour, dashes, width, marker
CURVES = [("pers", "persistence", "Persistence", cs.INK, (0, (4, 2)), 1.2, "o"),
          ("mr", "mr_persistence", "Mean-reverting persistence", cs.INK, (0, (1, 1.6)), 1.4, None),
          ("static", "static", "Static base", STATIC_C, "-", 1.4, None),
          ("ema", "ema_held", TCAL, cs.EMA, "-", 1.7, "o"),
          ("decay", "ema_decay", "Age-decayed EMA", cs.ORANGE, "-", 1.5, "o"),
          ("kalman", "kalman_ou", "Time-stamped Kalman filter", KAL_C, "-", 1.3, None)]
BANDS_TOP, BANDS_BOTTOM = ("pers", "ema"), ("ema", "decay")
SKIP_BOTTOM = ("pers", "static")      # persistence is the zero line; static is far below at short ages
NATIVE = ("dow", "native", "ema_adaptive")      # drawn in the Dow column only
NAT_LABEL = "EMA, native Dow cadence"
NAT_DODGE = 10 ** 0.08                # x factor for the native points (clear of the triangles in (d))
YLIM = {"top": {"fcc": (0.0, 1.3), "dow": (0.0, 1.8)}, "bottom": (-100.0, 90.0)}
KEY_X = {"fcc": 0.45, "dow": 0.30}     # "below -100%" key, axes fraction; in (d) clear of the native bars
LEGEND_GAP_IN = 0.12                   # strip kept free above the panels = legend height + this
EDGES = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]
LOW_SUPPORT = 0.01


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mid(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hi = np.where(np.isfinite(hi), hi, lo * 2)
    lo = np.where(lo > 0, lo, hi / 2)
    return np.sqrt(lo * hi)


def load(path: Path):
    d = pd.read_csv(path)
    out = {}
    for key, (proc, by, _) in PANELS.items():
        g = d[(d.process == proc) & (d.by == by)]
        if g.empty:
            raise SystemExit(f"{path}: no rows for process={proc}, by={by}")
        no_ret = g[~np.isfinite(g.age_lo_h)]
        g = g[np.isfinite(g.age_lo_h)]
        tab = {}
        for k, rule, *_ in CURVES:
            r = g[g.rule == rule].sort_values("age_lo_h").set_index("bin")
            if r.empty:
                raise SystemExit(f"{path}: rule {rule} missing for {proc}/{by}")
            tab[k] = r
        bins = tab["pers"].index
        for k in tab:
            if not tab[k].index.equals(bins):
                raise SystemExit(f"{proc}/{by}: bins of {k} differ from persistence")
        n_all = int(tab["pers"].n_steps.sum() + no_ret[no_ret.rule == "persistence"].n_steps.sum())
        out[key] = dict(tab=tab, x=mid(tab["pers"].age_lo_h, tab["pers"].age_hi_h),
                        lo=tab["pers"].age_lo_h.values, hi=tab["pers"].age_hi_h.values,
                        frac=tab["pers"].n_steps.values / n_all, n_all=n_all,
                        no_ret=int(no_ret[no_ret.rule == "persistence"].n_steps.sum()))
    # the EMA drawn is ema_held; it must equal ema_adaptive where the alpha is the native one
    for proc, by in (("fcc", "pooled_levels"), ("dow", "native")):
        a = d[(d.process == proc) & (d.by == by) & (d.rule == "ema_adaptive")].sort_values("bin")
        h = d[(d.process == proc) & (d.by == by) & (d.rule == "ema_held")].sort_values("bin")
        cols = ["nrmse", "nrmse_ci_lo", "nrmse_ci_hi", "skill_vs_pers", "skill_ci_lo", "skill_ci_hi"]
        if not np.allclose(a[cols].to_numpy(float), h[cols].to_numpy(float), equal_nan=True):
            raise SystemExit(f"ema_held differs from ema_adaptive on {proc}/{by}")
    # native Dow cadence alone, for the points in (b,d)
    proc, by, rule = NATIVE
    g = d[(d.process == proc) & (d.by == by) & (d.rule == rule)]
    no_ret = int(g[~np.isfinite(g.age_lo_h)].n_steps.sum())
    r = g[np.isfinite(g.age_lo_h)].sort_values("age_lo_h").set_index("bin")
    if r.empty:
        raise SystemExit(f"{path}: no rows for process={proc}, by={by}, rule={rule}")
    pooled_bins = set(zip(out["dow"]["lo"], out["dow"]["hi"]))
    if not set(zip(r.age_lo_h, r.age_hi_h)) <= pooled_bins:
        raise SystemExit(f"{proc}/{by}: age bins differ from those of the pooled Dow panel")
    x = mid(r.age_lo_h, r.age_hi_h)
    if not np.all((x * NAT_DODGE < r.age_hi_h.values) | ~np.isfinite(r.age_hi_h.values)):
        raise SystemExit("a native point would leave its bin")
    n_all = int(r.n_steps.sum()) + no_ret
    out["dow"]["native"] = dict(tab=r, x=x, lo=r.age_lo_h.values, hi=r.age_hi_h.values,
                                frac=r.n_steps.values / n_all, n_all=n_all, no_ret=no_ret)
    return d, out


def style_x(ax, key, show_labels):
    ax.set_xscale("log")
    ax.set_xlim(*((0.12, 150) if key == "fcc" else (0.92, 260)))
    ticks = [e for e in EDGES if ax.get_xlim()[0] <= e <= ax.get_xlim()[1]]
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks] if show_labels else [])


def draw(ax, P, row, key):
    tab, x = P["tab"], P["x"]
    # low-support bins: shaded column
    for lo, hi, f in zip(P["lo"], P["hi"], P["frac"]):
        if f < LOW_SUPPORT:
            ax.axvspan(lo, hi if np.isfinite(hi) else ax.get_xlim()[1] * 1.5, color=LOW_C, lw=0, zorder=0)
    bands = BANDS_TOP if row == "top" else BANDS_BOTTOM
    ylo, yhi = YLIM["top"][key] if row == "top" else YLIM["bottom"]
    clipped = []
    for k, rule, label, col, dash, lw, mk in CURVES:
        if row == "bottom" and k in SKIP_BOTTOM:
            continue
        t = tab[k]
        if row == "top":
            y, lo, hi = t.nrmse.values, t.nrmse_ci_lo.values, t.nrmse_ci_hi.values
        else:
            y, lo, hi = 100 * t.skill_vs_pers.values, 100 * t.skill_ci_lo.values, 100 * t.skill_ci_hi.values
        if k in bands:
            ax.fill_between(x, lo, hi, color=col, alpha=0.16 if k != "pers" else 0.13, lw=0, zorder=1)
        ax.plot(x, y, color=col, ls=dash, lw=lw, zorder=3 if k in ("ema", "decay") else 2.5,
                marker=mk, ms=3.2, mfc="white" if k == "pers" else col, mec=col, mew=0.9)
        for xi, yi in zip(x, y):
            if yi < ylo or yi > yhi:
                clipped.append((k, float(xi), float(yi)))
    # native Dow cadence alone: open diamonds with their 95% intervals
    nat = None
    N = P.get("native")
    if N is not None:
        t = N["tab"]
        if row == "top":
            y, lo, hi = t.nrmse.values, t.nrmse_ci_lo.values, t.nrmse_ci_hi.values
        else:
            y, lo, hi = 100 * t.skill_vs_pers.values, 100 * t.skill_ci_lo.values, 100 * t.skill_ci_hi.values
        xn = N["x"] * NAT_DODGE
        nat = ax.errorbar(xn, y, yerr=[y - lo, hi - y], fmt="D", ms=3.6, mfc="white", mec=cs.EMA, mew=0.9,
                          ecolor=cs.EMA, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=4, label=NAT_LABEL)
        for xi, yi in zip(xn, y):
            if yi < ylo or yi > yhi:
                clipped.append(("native", float(xi), float(yi)))
    # off-axis values: one triangle on the axis per curve; curves clipped in the same bin are spread sideways
    colour = {c[0]: c[3] for c in CURVES}
    colour["native"] = cs.EMA
    for xi in sorted({c[1] for c in clipped}):
        here = [c for c in clipped if c[1] == xi]
        for i, (k, _, yi) in enumerate(here):
            xo = xi * 10 ** (0.045 * (i - (len(here) - 1) / 2))
            ax.plot([xo], [ylo if yi < ylo else yhi], marker="v" if yi < ylo else "^", ms=5.5, color=colour[k],
                    mec="white", mew=0.5, clip_on=False, zorder=6, ls="")
    ax.set_ylim(ylo, yhi)
    if row == "bottom":
        ax.axhline(0, color=cs.INK, ls=(0, (4, 2)), lw=1.0, zorder=2)
    return clipped, nat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--age-csv", default=str(AGE_CSV))
    a = ap.parse_args()
    src = Path(a.age_csv)
    d, P = load(src)

    W = cs.apply()
    fig = cs.figure(height_in=5.0)
    gs = GridSpec(2, 2, figure=fig, left=0.08, right=0.99, bottom=0.08, top=0.86, wspace=0.2, hspace=0.26)
    axes = {}
    clipped = {}
    nat_handle = None
    for c, key in enumerate(("fcc", "dow")):
        for r, row in enumerate(("top", "bottom")):
            ax = fig.add_subplot(gs[r, c], sharex=axes.get((key, "top")))
            axes[(key, row)] = ax
            style_x(ax, key, show_labels=(row == "bottom"))
            clipped[(key, row)], nat = draw(ax, P[key], row, key)
            nat_handle = nat_handle or nat
            ax.grid(axis="y", color="#EBEBEB", lw=0.6, zorder=0)
            if row == "top":
                ax.set_title(PANELS[key][2], pad=6)
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_yticks(np.arange(0, YLIM["top"][key][1] + 1e-9, 0.2 if key == "fcc" else 0.5))
                ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
            else:
                ax.set_xlabel("Feedback age (h)")
                ax.set_yticks([-100, -50, 0, 50])
        axes[(key, "top")].set_ylabel(r"RMSE / $\sigma_y$" if c == 0 else "")
        axes[(key, "bottom")].set_ylabel("MSE reduction vs\npersistence (%)" if c == 0 else "")
    # low-support label, once per column, at the top of the upper panel
    for key in ("fcc", "dow"):
        ax = axes[(key, "top")]
        for lo, hi, f, xm in zip(P[key]["lo"], P[key]["hi"], P[key]["frac"], P[key]["x"]):
            if f < LOW_SUPPORT:
                ax.text(xm, YLIM["top"][key][1] * 0.985, "<1% of\nsteps", ha="center", va="top", fontsize=8,
                        color=cs.GREY, linespacing=1.0, zorder=7)
    # key for the triangles, in the lower panel that has them
    for key in ("fcc", "dow"):
        if clipped[(key, "bottom")]:
            ax = axes[(key, "bottom")]
            ax.plot([KEY_X[key]], [0.075], marker="v", ms=5.5, color=cs.GREY, mec="white", mew=0.5, ls="",
                    transform=ax.transAxes, clip_on=False, zorder=7)
            ax.text(KEY_X[key] + 0.025, 0.075, "below −100%", transform=ax.transAxes, fontsize=8, color=cs.GREY,
                    va="center", ha="left", zorder=7)
    handles = [Line2D([], [], color=col, ls=dash, lw=lw, marker=mk, ms=3.2,
                      mfc="white" if k == "pers" else col, mec=col, mew=0.9, label=label)
               for k, rule, label, col, dash, lw, mk in CURVES]
    # three columns, filled top to bottom: persistence, EMA and the native EMA points; the two age-aware
    # rules' neighbours; static and Kalman
    legend_handles = [handles[0], handles[3], nat_handle, handles[1], handles[4], handles[2], handles[5]]
    leg_kw = dict(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.998), columnspacing=2.2, handlelength=2.6,
                  borderaxespad=0.2)
    # the legend is anchored to the figure, so the panels are fitted below it first: measure it, remove it,
    # fit, then draw it again (0.5 in was the reserve for the two-row legend; the gap below it is kept)
    leg = fig.legend(legend_handles, [h.get_label() for h in legend_handles], **leg_kw)
    fig.canvas.draw()
    leg_h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    leg.remove()
    cs.fit_gridspec(fig, gs, top_reserve_in=leg_h + LEGEND_GAP_IN)
    fig.legend(legend_handles, [h.get_label() for h in legend_handles], **leg_kw)
    for (key, row), lab in zip([("fcc", "top"), ("dow", "top"), ("fcc", "bottom"), ("dow", "bottom")],
                               ["(a)", "(b)", "(c)", "(d)"]):
        ax = axes[(key, row)]
        cs.panel_label(fig, ax, lab, dx=-0.055 if key == "fcc" else -0.035)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pdf = cs.save(fig, out / "fig_age_curves.pdf")

    # ---------------- provenance ----------------
    L = ["fig_age_curves (Figure S1 of the Supplementary Material): error against feedback age",
         f"source: {src}  sha256 {sha256(src)}",
         "  produced by t5_correctors/code/src/rev_t5/t5_report.py (block bootstrap, same blocks for every base,",
         "  mask and rule; B = 2000; percentile 95% intervals); nine classical bases",
         "checked: ema_held == ema_adaptive on fcc/pooled_levels and dow/native (the Dow panels use ema_held)",
         f"printed width {W:.2f} in, height 5.00 in", ""]
    for key in ("fcc", "dow"):
        proc, by, title = PANELS[key]
        p = P[key]
        L.append(f"[{key}] process={proc} by={by}: {p['n_all']} scored steps; not drawn: {p['no_ret']} "
                 f"({100 * p['no_ret'] / p['n_all']:.2f}%) before any value had returned")
        hdr = "  bin (h)      share   " + "  ".join(f"{k:>16s}" for k, *_ in CURVES)
        L.append("  RMSE/sigma_y, [95% interval] for banded curves")
        L.append(hdr)
        for i, (lo, hi, f) in enumerate(zip(p["lo"], p["hi"], p["frac"])):
            row = []
            for k, *_ in CURVES:
                t = p["tab"][k].iloc[i]
                row.append(f"{t.nrmse:.3f} [{t.nrmse_ci_lo:.2f},{t.nrmse_ci_hi:.2f}]" if k in BANDS_TOP
                           else f"{t.nrmse:16.3f}")
            L.append(f"  {lo:6g}-{hi:<6g} {100 * f:6.2f}%  " + "  ".join(f"{s:>16s}" for s in row))
        L.append("  MSE reduction vs persistence (%), [95% interval] for banded curves")
        L.append("  bin (h)      share   " + "  ".join(f"{k:>18s}" for k, *_ in CURVES if k not in SKIP_BOTTOM))
        for i, (lo, hi, f) in enumerate(zip(p["lo"], p["hi"], p["frac"])):
            row = []
            for k, *_ in CURVES:
                if k in SKIP_BOTTOM:
                    continue
                t = p["tab"][k].iloc[i]
                s = 100 * t.skill_vs_pers
                row.append(f"{s:.1f} [{100 * t.skill_ci_lo:.0f},{100 * t.skill_ci_hi:.0f}]" if k in BANDS_BOTTOM
                           else f"{s:.1f}")
            L.append(f"  {lo:6g}-{hi:<6g} {100 * f:6.2f}%  " + "  ".join(f"{s:>18s}" for s in row))
        cl = clipped[(key, "bottom")]
        L.append("  off the axis of the lower panel (triangles): "
                 + (", ".join(f"{k} at {x:.3g} h: {y:.0f}%" for k, x, y in cl) if cl else "none"))
        L.append("  bins below 1% of the scored steps (shaded): "
                 + ", ".join(f"{lo:g}-{hi:g} h ({100 * f:.2f}%)" for lo, hi, f in zip(p["lo"], p["hi"], p["frac"])
                             if f < LOW_SUPPORT))
        N = p.get("native")
        if N is not None:
            proc_n, by_n, rule_n = NATIVE
            L.append(f"  native Dow cadence alone, open diamonds with bars in (b,d): process={proc_n} by={by_n} "
                     f"rule={rule_n}; {N['n_all']} scored steps; not drawn: {N['no_ret']} "
                     f"({100 * N['no_ret'] / N['n_all']:.2f}%) before any value had returned")
            L.append(f"  drawn at {NAT_DODGE:.3f} x the bin centre (inside the bin); every bin holds >= 1% of the "
                     "native steps" if (N["frac"] >= LOW_SUPPORT).all() else
                     f"  drawn at {NAT_DODGE:.3f} x the bin centre (inside the bin)")
            L.append("  bin (h)      share    RMSE/sigma_y [95% interval]   MSE reduction vs persistence (%) [95% interval]")
            cut = []
            for (lo, hi, f), (_, t) in zip(zip(N["lo"], N["hi"], N["frac"]), N["tab"].iterrows()):
                L.append(f"  {lo:6g}-{hi:<6g} {100 * f:6.2f}%  {t.nrmse:6.3f} [{t.nrmse_ci_lo:.3f}, {t.nrmse_ci_hi:.3f}]"
                         f"      {100 * t.skill_vs_pers:+7.1f} [{100 * t.skill_ci_lo:+.1f}, {100 * t.skill_ci_hi:+.1f}]")
                for panel, (a_lo, a_hi), (v_lo, v_hi) in (
                        ("b", YLIM["top"][key], (t.nrmse_ci_lo, t.nrmse_ci_hi)),
                        ("d", YLIM["bottom"], (100 * t.skill_ci_lo, 100 * t.skill_ci_hi))):
                    if v_lo < a_lo or v_hi > a_hi:
                        cut.append(f"({panel}) {lo:g}-{hi:g} h [{v_lo:.4g}, {v_hi:.4g}]")
            L.append("  bars cut at the frame: " + ("; ".join(cut) if cut else "none"))
        L.append("")
    L.append("caption (suggested for the native points): open diamonds with bars, the training-calibrated EMA at the "
             "native Dow cadence alone, with 95% intervals")
    L.append("")

    # numbers quoted in Section 4, recomputed from the same file
    def sk(proc, by, rule, lo):
        r = d[(d.process == proc) & (d.by == by) & (d.rule == rule) & (d.age_lo_h == lo)].iloc[0]
        return 100 * r.skill_vs_pers, 100 * r.skill_ci_lo, 100 * r.skill_ci_hi

    L.append("text check (Section 4, 'Error against feedback age'), recomputed from the file:")
    for lo, lab in ((0.5, "0.5-1 h"), (1, "1-2 h"), (2, "2-4 h"), (8, "8-16 h"), (16, "16-32 h"), (32, "32-64 h")):
        s = sk("fcc", "pooled_levels", "ema_held", lo)
        L.append(f"  FCC EMA {lab}: {s[0]:+.1f}% [{s[1]:+.1f}, {s[2]:+.1f}]")
    nat = d[(d.process == "dow") & (d.by == "native") & (d.rule == "persistence")]
    share = nat[(nat.age_lo_h >= 4) & (nat.age_hi_h <= 16)].n_steps.sum() / nat.n_steps.sum()
    L.append(f"  Dow native: share of scored assays aged 4-16 h {100 * share:.1f}%")
    for lo, lab in ((4, "4-8 h"), (8, "8-16 h")):
        s = sk("dow", "native", "ema_held", lo)
        L.append(f"  Dow native EMA {lab}: {s[0]:+.1f}% [{s[1]:+.1f}, {s[2]:+.1f}]")
    for lo, lab in ((4, "4-8 h"), (16, "16-32 h"), (32, "32-64 h"), (64, "64-128 h")):
        s = sk("dow_thin", "pooled_k1-6", "ema_held", lo)
        L.append(f"  Dow pooled EMA (alpha held) {lab}: {s[0]:+.1f}% [{s[1]:+.1f}, {s[2]:+.1f}]")
    for key in ("fcc", "dow"):
        p = P[key]
        ok = p["frac"] >= LOW_SUPPORT
        L.append(f"  {key}: mean-reverting persistence, max over bins with >= 1% of steps: "
                 f"{100 * p['tab']['mr'].skill_vs_pers.values[ok].max():.1f}%")

    def add(key, lo_min, lo_max, support_only):
        p = P[key]
        sel = (p["lo"] >= lo_min) & (p["lo"] <= lo_max) & ((p["frac"] >= LOW_SUPPORT) | (not support_only))
        e = p["tab"]["ema"].skill_vs_pers.values[sel]
        v = np.r_[p["tab"]["decay"].skill_vs_pers.values[sel] - e, p["tab"]["kalman"].skill_vs_pers.values[sel] - e]
        return 100 * v.min(), 100 * v.max()

    L.append("  age-aware rules minus EMA, percentage points: FCC 16-64 h %+.1f to %+.1f; "
             "Dow pooled >= 8 h, bins with >= 1%% of steps %+.1f to %+.1f; all bins >= 8 h %+.1f to %+.1f"
             % (*add("fcc", 16, 32, True), *add("dow", 8, 1e9, True), *add("dow", 8, 1e9, False)))
    (out / "fig_age_curves.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
