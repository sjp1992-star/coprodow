#!/usr/bin/env python3
"""Figure 4 (fig_feature_value_v3b): variable selection per process, Dow against FCC at a matched feedback gap.

One row per selector, in the row order of the per-process selection table: the change in deployed R2 relative to
all features, mean over the five classical bases (Ridge, ElasticNet, RandomForest, XGBoost, HistGBDT), for Dow
(every assay returned) and for FCC at 2% retention, whose mean gap between returned labels (8.5 h) is the closest to
Dow's (9.5 h).  The two changes of a selector are joined by a grey line; thin lines just above (Dow) and below (FCC)
each row are the paired 95% intervals (Dow: one-week blocks and three seeds; FCC: blocks of three 144-record bins and the three
canonical masks, resampled jointly), and an arrowhead marks an interval that continues past the left end of the
axis.  The changes and intervals are read from the per-process effect files (--fs-dir) and checked, after rounding
to three decimals, against every printed cell of the table with intervals (--table); the script stops on any
difference.  The mean gaps are those of Figure 5 (classical result CSVs).  Drawn at the printed width of one
column (252 pt).

    python fig_feature_value_v3b.py <out dir> [--bundle DIR] [--fs-dir DIR] [--table TEX]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import cep_figstyle as cs  # noqa: E402
import figdata as fd  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DOW_C, FCC_C, INK, GREY, LGREY = cs.ORANGE, cs.EMA, cs.INK, cs.GREY, cs.LGREY
DEFAULT_TABLE = fd.PKG / "analysis/statistics/expected/table_supp_fs_per_process.tex"
FCC_LEVEL = 2.0                                                     # FCC retention shown (%)
COLUMN_PT = 252.0                                                   # elsarticle 5p: \columnwidth
CLIP = -0.10                                                        # intervals are drawn from here
XLIM, XTICKS = (CLIP - 0.005, 0.085), [-0.08, -0.04, 0.0, 0.04, 0.08]
# row order and labels of the printed table
ORDER = ["lasso", "prune_lasso", "stability", "kiv_stability", "collinearity_prune", "corr_topk", "mutual_info",
         "tree_importance"]
TEX_LABEL = {"lasso": r"LASSO", "prune_lasso": r"Prune+LASSO", "stability": r"Stability",
             "kiv_stability": r"KIV stability", "collinearity_prune": r"Collinearity prune",
             "corr_topk": r"Corr.\ top-$k$", "mutual_info": r"Mutual info.", "tree_importance": r"Tree importance"}
LABEL = {k: v.replace(r"\ ", " ").replace("$k$", "k") for k, v in TEX_LABEL.items()}
COLS = ["dow", 50.0, 30.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0]          # printed column order
DENSE = (50.0, 30.0, 20.0)                                          # cell level, no interval
SPARSE = (10.0, 5.0, 3.0, 2.0, 1.0)

# font sizes and line widths at the printed size
STYLE = {"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 9, "legend.fontsize": 8.5,
         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8}


def fmt(v: float) -> str:
    """A value as the table prints it."""
    s = f"{v:+.3f}"
    return s.replace("-", "$-$")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_effects(fs_dir: Path) -> pd.DataFrame:
    """One row per (selector, column): est, lo, hi (lo/hi = 95% interval, or the three-mask range for 20-50%)."""
    m5 = fd.t3_fs_effects("mean5", fs_dir)
    if m5 is None:
        raise SystemExit(f"no per-process effect files in {fs_dir}")
    dense = pd.read_csv(Path(fs_dir) / "fs_effects_cell_level_fcc_dense.csv")
    rows = []
    for _, r in m5.iterrows():
        if r.n_bases != 5:
            raise SystemExit(f"{r.process} {r.selector}: {r.n_bases} bases, expected 5")
        col = "dow" if r.process == "dow" else float(r.ret)
        rows.append(dict(selector=r.selector, col=col, est=r.d_dep, lo=r.d_dep_lo_two, hi=r.d_dep_hi_two,
                         kind="interval"))
    for _, r in dense.iterrows():
        if r.n_bases != 5 or r.n_masks != 3:
            raise SystemExit(f"dense {r.ret} {r.selector}: {r.n_bases} bases, {r.n_masks} masks")
        rows.append(dict(selector=r.selector, col=float(r.ret), est=r.d_dep_mean5, lo=r.d_dep_mask_min,
                         hi=r.d_dep_mask_max, kind="range"))
    e = pd.DataFrame(rows)
    want = {(s, c) for s in ORDER for c in COLS}
    have = set(zip(e.selector, e.col))
    if have != want or len(e) != len(want):
        raise SystemExit(f"effect files: missing {sorted(want - have, key=str)}, extra {sorted(have - want, key=str)}")
    return e


def read_table(tex: Path) -> dict:
    """Printed cells of the table with intervals: {(selector, col): (est, lo, hi, brackets, star)} as strings."""
    body = tex.read_text()
    body = body[body.index(r"\midrule") + len(r"\midrule"):body.index(r"\bottomrule")]
    lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip()]
    if len(lines) != 2 * len(ORDER):
        raise SystemExit(f"{tex.name}: {len(lines)} body lines, expected {2 * len(ORDER)}")
    by_label = {v: k for k, v in TEX_LABEL.items()}
    out, order = {}, []
    for est_line, ci_line in zip(lines[0::2], lines[1::2]):
        est = [c.strip() for c in est_line.rstrip("\\").split("&")]
        ci = [c.strip() for c in ci_line.rstrip("\\").split("&")]
        sel = by_label.get(est[0])
        if sel is None or ci[0] != "" or len(est) != 10 or len(ci) != 10:
            raise SystemExit(f"{tex.name}: cannot read row {est_line[:40]!r}")
        order.append(sel)
        for c, ev, iv in zip(COLS, est[1:], ci[1:]):
            m = re.fullmatch(r"\{\\scriptsize ([\[(])(.+), (.+)([\])])\}", iv)
            if m is None:
                raise SystemExit(f"{tex.name}: cannot read interval {iv!r}")
            out[(sel, c)] = (ev.replace("$^{*}$", ""), m.group(2), m.group(3), m.group(1) + m.group(4),
                             ev.endswith("$^{*}$"))
    if order != ORDER:
        raise SystemExit(f"{tex.name}: row order {order}, expected {ORDER}")
    return out


def check(e: pd.DataFrame, printed: dict) -> int:
    n = 0
    for _, r in e.iterrows():
        p_est, p_lo, p_hi, brackets, star = printed[(r.selector, r.col)]
        mine = (fmt(r.est), fmt(r.lo), fmt(r.hi))
        if mine != (p_est, p_lo, p_hi):
            raise SystemExit(f"{r.selector} {r.col}: effect files give {mine}, table prints {(p_est, p_lo, p_hi)}")
        if brackets != ("[]" if r.kind == "interval" else "()"):
            raise SystemExit(f"{r.selector} {r.col}: bracket {brackets} for a {r.kind}")
        excl = r.kind == "interval" and (r.lo > 0 or r.hi < 0)
        if star != excl:
            raise SystemExit(f"{r.selector} {r.col}: star {star}, interval excludes zero {excl}")
        n += 1
    return n


def gaps(src: dict) -> tuple[dict, float]:
    c = fd.cells(src)
    g = fd.per_retention(c).gap_h
    fcc = {float(r): float(v) for r, v in g.items()}
    if set(fcc) != set(DENSE + SPARSE):
        raise SystemExit(f"FCC retentions {sorted(fcc)}")
    dow = c[(c.process == "Dow") & (c.src == "dow_classical")].gap_h.unique()
    if len(dow) != 1:
        raise SystemExit(f"Dow mean gap not unique in the classical CSV: {dow}")
    return fcc, float(dow[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    ap.add_argument("--fs-dir", default=str(fd.T3_FS), help="per-process effect CSVs (fs_effects_mean5_*.csv, "
                    "fs_effects_cell_level_fcc_dense.csv)")
    ap.add_argument("--table", default=str(DEFAULT_TABLE), help="the printed table with intervals, for the check")
    a = ap.parse_args()
    src = fd.sources(a)
    e = read_effects(Path(a.fs_dir))
    n_checked = check(e, read_table(Path(a.table)))
    fcc_gap, dow_gap = gaps(src)
    pick = lambda col: e[e.col == col].set_index("selector").loc[ORDER]
    D, F = pick("dow"), pick(FCC_LEVEL)

    # ---------------- figure ----------------
    cs.apply(width_frac=COLUMN_PT / cs.TEXTWIDTH_PT)
    plt.rcParams.update(STYLE)
    fig = cs.figure(height_in=3.35)
    gs = fig.add_gridspec(1, 1, left=0.3, right=0.97, top=0.86, bottom=0.14)
    ax = fig.add_subplot(gs[0, 0])
    n = len(ORDER)
    y = np.arange(n)[::-1].astype(float)
    off, ms = 0.18, 6.0
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    cut = []
    for yi, sel in zip(y, ORDER):
        d, f = D.loc[sel], F.loc[sel]
        ax.plot([d.est, f.est], [yi, yi], color=LGREY, lw=1.4, zorder=1, solid_capstyle="round")
        for r, yy, c, name in ((d, yi + off, DOW_C, "Dow"), (f, yi - off, FCC_C, "FCC")):
            ax.plot([max(r.lo, CLIP), r.hi], [yy, yy], color=c, alpha=0.45, lw=1.0, zorder=2, solid_capstyle="butt")
            if r.lo < CLIP:
                ax.plot(CLIP, yy, marker="<", ms=3.6, color=c, alpha=0.7, mew=0, zorder=2)
                cut.append((sel, name, r.lo))
            if r.hi > XLIM[1]:
                raise SystemExit(f"{sel} {name}: interval end {r.hi:+.3f} beyond the axis")
        ax.plot(d.est, yi, "o", ms=ms, color=DOW_C, mew=0, zorder=3)
        ax.plot(f.est, yi, "o", ms=ms, color=FCC_C, mew=0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[s] for s in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(["0" if v == 0 else f"{v:.2f}".replace("-", "−") for v in XTICKS])
    ax.set_ylim(-0.6, n - 0.3)
    ax.set_xlabel(r"Change versus all features (deployed $R^{2}$)")
    ax.text(0.003, n - 0.45, "helps →", fontsize=8, color=GREY, va="center")
    ax.text(-0.003, n - 0.45, "← hurts", fontsize=8, color=GREY, va="center", ha="right")
    h = [Line2D([], [], marker="o", ls="", color=DOW_C, ms=ms, mew=0, label="Dow"),
         Line2D([], [], marker="o", ls="", color=FCC_C, ms=ms, mew=0, label=f"FCC, {FCC_LEVEL:g}% retention"),
         Line2D([], [], color=GREY, lw=1.0, alpha=0.8, label="95% interval")]
    cs.fit_gridspec(fig, gs, pad_in=0.03, top_reserve_in=0.30)       # the legend goes into the reserved strip
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.997), handletextpad=0.3,
               columnspacing=1.2, handlelength=1.4)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_feature_value_v3b.pdf")

    # ---------------- provenance ----------------
    fsd = Path(a.fs_dir)
    files = [fsd / "fs_effects_mean5_dow.csv", fsd / "fs_effects_mean5_fcc.csv",
             fsd / "fs_effects_cell_level_fcc_dense.csv", Path(a.table), src["fcc_classical"], src["dow_classical"]]
    info = ["Figure 4 (fig_feature_value_v3b): change in deployed R2 versus all features, mean over five classical "
            f"bases, Dow and FCC {FCC_LEVEL:g}%",
            *[f"input {p}  sha256={sha(p)}" for p in files],
            f"checked against the printed table: {n_checked} cells (value and interval or range, 3 decimals, stars)",
            f"mean gap (h): Dow {dow_gap:.3f}, FCC {FCC_LEVEL:g}% {fcc_gap[FCC_LEVEL]:.3f}",
            f"x-axis {XLIM[0]:+.3f} to {XLIM[1]:+.3f}; intervals drawn from {CLIP:+.2f}; cut: "
            + ("; ".join(f"{LABEL[s]} {p} (to {lo:+.4f})" for s, p, lo in cut) or "none"),
            f"selector: Dow change [95% interval] | FCC {FCC_LEVEL:g}% change [95% interval]"]
    for sel in ORDER:
        d, f = D.loc[sel], F.loc[sel]
        info.append(f"{LABEL[sel]}: {d.est:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}] | {f.est:+.4f} [{f.lo:+.4f}, {f.hi:+.4f}]")
    (out / "fig_feature_value_v3b.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[len(files) + 1:]))


if __name__ == "__main__":
    main()
