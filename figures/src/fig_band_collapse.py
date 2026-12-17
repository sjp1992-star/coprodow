#!/usr/bin/env python3
"""Figure 3 (fig_band_collapse): correction narrows the model spread.

Every number comes from the result CSVs through figdata.py (Table 1 values, validity, band widths, Spearman rho).

    python fig_band_collapse.py <out dir> [--bundle DIR] [--fcc-deep CSV] [--dow-deep CSV] [--tag TEXT]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import cep_figstyle as cs  # noqa: E402
import figdata as fd  # noqa: E402

import matplotlib as mpl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BAND_ALL, BAND_CL = "#EDEDED", "#D6D6D6"


def dumbbell(ax, pb, proc, xlim):
    d = pb[pb.process == proc].set_index("base_model")
    order = list(d.sort_values("static").index)                     # best static at the top
    n = len(order)
    ys = np.arange(n) + 4.0                                         # two summary rows underneath
    valid = [m for m in order if d.loc[m, "valid"]]
    cl = [m for m in valid if d.loc[m, "family"] in fd.CLASSICAL_HYBRID]
    dep_all = d.loc[valid, "corrected"]
    dep_cl = d.loc[cl, "corrected"]
    ax.axvspan(dep_all.min(), dep_all.max(), color=BAND_ALL, zorder=0, lw=0)
    ax.axvspan(dep_cl.min(), dep_cl.max(), color=BAND_CL, zorder=0, lw=0)
    for y, m in zip(ys, order):
        s, c = d.loc[m, "static"], d.loc[m, "corrected"]
        col = cs.FAM[d.loc[m, "family"]]
        if not d.loc[m, "valid"]:
            sx = max(s, xlim[0] + 0.01)
            ax.plot([sx, c], [y, y], color=cs.GREY, lw=1, ls=(0, (2, 2)), zorder=1)
            ax.scatter(sx, y, s=30, marker="<" if s < xlim[0] else "o", facecolor="white", edgecolor=col, lw=1.1, zorder=3)
            ax.text(sx + 0.03, y - 0.3, f"static {s:.2f}†".replace("-", "−"), fontsize=8, color=cs.GREY, va="top")
        else:
            ax.plot([s, c], [y, y], color=cs.LGREY, lw=1.3, zorder=1, solid_capstyle="round")
            ax.scatter(s, y, s=30, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
        ax.scatter(c, y, s=34, color=col, zorder=4, lw=0)
    labels = [d.loc[m, "label"] + ("†" if not d.loc[m, "valid"] else "") for m in order]
    st = d.loc[valid, "static"]
    ax.axhline(2.8, color=cs.LGREY, lw=0.6)
    # printed widths from the 3-decimal per-base means, as the macros (__per_method__ rounds before the range)
    w_st, w_dep, w_cl = st.round(3).max() - st.round(3).min(), fd.band(pb, proc), fd.band(pb, proc, fd.CLASSICAL_HYBRID)
    for y, (lo, hi), w, fc, ec in [(1.6, (st.min(), st.max()), w_st, "white", cs.GREY),
                                   (0.3, (dep_all.min(), dep_all.max()), w_dep, cs.INK, cs.INK)]:
        ax.plot([lo, hi], [y, y], color=ec, lw=2.0, solid_capstyle="butt", zorder=2)
        ax.scatter([lo, hi], [y, y], s=22, facecolor=fc, edgecolor=ec, lw=1.1, zorder=3)
        ax.text((lo + hi) / 2, y + 0.22, f"width {w:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=ec, fontweight="bold")
    ax.set_yticks(list(ys) + [1.6, 0.3])
    ax.set_yticklabels(labels + ["Static spread", "Deployed band"])
    for t, m in zip(ax.get_yticklabels(), order + [None, None]):
        if m is None:
            t.set_fontweight("bold"); t.set_color(cs.INK)
        else:
            t.set_color(cs.INK if d.loc[m, "valid"] else cs.GREY)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.4, ys[-1] + 0.9)
    ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"Test $R^2$")
    ax.set_title(proc, fontsize=9.5, fontweight="bold", loc="left", pad=14)
    ax.text(dep_cl.max() + (0.012 if proc == "Dow" else -0.012), ys[-1] + 0.55, f"classical band\n{w_cl:.3f}",
            ha="left" if proc == "Dow" else "right", va="bottom", fontsize=8, color=cs.INK, linespacing=1.0)
    return dict(static_spread=round(w_st, 3), deployed_band=round(w_dep, 3), classical_band=round(w_cl, 3))


def rankplot(ax, xs, ys_, labs, fam, xl, yl, rho, hi, title):
    rx = rankdata(-np.asarray(xs)); ry = rankdata(-np.asarray(ys_)); n = len(xs)
    ax.plot([1, n], [1, n], ls=(0, (3, 3)), color=cs.GREY, lw=0.8, zorder=0)
    for a, b, m in zip(rx, ry, labs):
        ax.scatter(a, b, s=26, color=cs.FAM[fam[m]], lw=0, zorder=3)
        if m in hi:
            ax.scatter(a, b, s=80, facecolor="none", edgecolor=cs.INK, lw=0.9, zorder=4)
            right = a > n / 2                                         # x axis is reversed: rank 1 on the right
            ax.annotate(fd.LABEL.get(m, m), (a, b), xytext=(8 if right else -8, 0), textcoords="offset points",
                        fontsize=8, ha="left" if right else "right", va="center", color=cs.INK)
    ax.set_xlim(n + 1, 0); ax.set_ylim(n + 1, 0)
    ticks = [t for t in (1, 5, 10, 15) if t <= n]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left")
    ax.text(1.0, 1.02, r"$\rho$ = " + f"{rho:.2f}".replace("-", "−"), transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    a = ap.parse_args()
    src = fd.sources(a)
    pb = fd.per_base(fd.cells(src))
    cs.apply()
    fig = cs.figure(height_in=7.0)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.9, 2.0], hspace=0.36, left=0.1, right=0.98, top=0.9, bottom=0.08)
    top = gs[0].subgridspec(1, 2, wspace=0.45)
    bot = gs[1].subgridspec(1, 3, wspace=0.5)
    axa = fig.add_subplot(top[0, 0]); axb = fig.add_subplot(top[0, 1])
    lo = min(pb.corrected.min(), pb[pb.valid].static.min())
    w_dow = dumbbell(axa, pb, "Dow", (min(-0.22, round(lo - 0.08, 1)), 0.86))
    w_fcc = dumbbell(axb, pb, "FCC", (0.18, 1.02))

    fam = dict(fd.FAMILY)
    rho = {}
    highlights = {}
    axes_bot = []
    for k, proc in enumerate(("Dow", "FCC")):
        d = pb[(pb.process == proc) & pb.valid].set_index("base_model")
        rho[proc] = fd.spearman_within(pb, proc)
        rs = rankdata(-d.static.values); rd = rankdata(-d.corrected.values)
        best_dep = d.corrected.idxmax()
        other = d.static.idxmax() if proc == "FCC" else d.index[int(np.argmax(rs - rd))]
        highlights[proc] = [best_dep, other]
        ax = fig.add_subplot(bot[0, k]); axes_bot.append(ax)
        rankplot(ax, d.static.values, d.corrected.values, list(d.index), fam, "Static rank", "Deployed rank",
                 rho[proc], highlights[proc], proc)
    dd = pb[pb.process == "Dow"].set_index("base_model"); ff = pb[pb.process == "FCC"].set_index("base_model")
    both = sorted(m for m in dd.index if m in ff.index and dd.loc[m, "valid"] and ff.loc[m, "valid"])
    rho["cross"] = fd.spearman_cross(pb)
    highlights["cross"] = [dd.loc[both, "corrected"].idxmax(), ff.loc[both, "corrected"].idxmax()]
    ax = fig.add_subplot(bot[0, 2]); axes_bot.append(ax)
    rankplot(ax, dd.loc[both, "corrected"].values, ff.loc[both, "corrected"].values, both, fam,
             "Dow deployed rank", "FCC deployed rank", rho["cross"], highlights["cross"], "Cross-process")

    cs.fit_gridspec(fig, gs, pad_in=0.03, top_reserve_in=0.5)
    for ax, s in zip([axa, axb] + axes_bot, "abcde"):
        cs.panel_label(fig, ax, s, dx=-0.05 if s in "ab" else -0.07, dy=0.02 if s in "ab" else 0.0)
    h = [Line2D([], [], marker="o", ls="", color=c, ms=5.5, label=f) for f, c in cs.FAM.items()]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=cs.INK, mew=1.0, ms=5.5, label="Static"),
          Line2D([], [], marker="o", ls="", color=cs.INK, ms=5.5, label="+ correction"),
          mpl.patches.Patch(color=BAND_CL, label="Classical + hybrid band"),
          mpl.patches.Patch(color=BAND_ALL, label="All-valid band")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.997), fontsize=8.5,
               handletextpad=0.3, columnspacing=1.0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_band_collapse.pdf")
    info = [fd.provenance(src, a.tag),
            "rho within Dow {:.4f}, FCC {:.4f}; cross-process {:.4f}".format(rho["Dow"], rho["FCC"], rho["cross"]),
            f"highlighted: {highlights}",
            f"Dow widths: {w_dow}", f"FCC widths: {w_fcc}",
            "invalid: " + ", ".join(f"{r.process} {r.base_model}" for r in pb[~pb.valid].itertuples())]
    (out / "fig_band_collapse.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[1:]))


if __name__ == "__main__":
    main()
