#!/usr/bin/env python3
"""Figure 1 (fig_study_design): benchmark design.

  - the counts come from the result files: bases per family (result CSVs), selectors (fs_sweep.csv), lag depths
    and the Dow variable count (dow_fe_ablation.csv), FCC variables (header of the FCC data file the loader reads);
    the Dow cadence is the modal step of the validation file;
  - the FCC ticks are the pipeline's own deployment masks (run_sparse_lab_sweep.build_masks, canonical mask 42) over
    the first 48 h of the FCC test period;
  - the Dow ticks are the recovered validation assay times in a 48-h window, read from the per-assay trace that
    make_dow_trace.py writes (it needs the Dow data).
Every text is checked to sit inside its card.

    python fig_study_design.py <out dir> [--bundle DIR] [--trace CSV]
"""
from __future__ import annotations

import argparse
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

DW, DH = 5.8, 3.45                       # layout units (inches at the drawing size); drawn at \textwidth
BODY, SMALL, TINY, TITLE = 9.0, 8.5, 8.0, 9.5
EQ = 10.0                                # formulas: their scripts ("base", "final") at 7 pt, as in the article text
INK, GREY, LG = cs.INK, "#7A7A7A", "#BDBDBD"
FIXED_FILL, FIXED_EDGE = "#F1F1F1", "#9A9A9A"
VAR_FILL, VAR_EDGE = "#EEF3FA", "#7E9CC4"
DOW_C, FCC_C, DEC_C = "#D55E00", "#1F4E79", "#C0392B"
FAMILIES = [("Linear", "Linear"), ("Tree", "Tree"), ("Hybrid", "Hybrid"), ("Deep TS", "Deep time series"),
            ("Recurrent", "Recurrent")]
FCC_PCTS = (50.0, 1.0)
FCC_STEP_H = 1 / 6                       # 10-min steps (run_sparse_lab_sweep.mean_gap_hours divides by 6)
SPAN_H = 48.0
DOW_T0 = "2017-02-19 20:46"              # Dow window shown (7 assays)
TCAL = "Training-calibrated EMA"
DEFAULT_TRACE = HERE.parent / "private_inputs/dow_trace_HistGBDT_42.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    ap.add_argument("--trace", default=str(DEFAULT_TRACE), help="make_dow_trace.py output (Dow assay times)")
    a = ap.parse_args()
    src = fd.sources(a)
    bundle = Path(a.bundle)

    # ---------------- counts ----------------
    c = fd.cells(src)
    bases = sorted(c.base_model.unique())
    unknown = [b for b in bases if b not in fd.FAMILY]
    if unknown:
        raise SystemExit(f"no family for {unknown}")
    fam_n = {k: sum(fd.FAMILY[b] == k for b in bases) for k, _ in FAMILIES}
    fs = fd.fs_sweep(bundle)
    n_sel = fs.fs_method.nunique() - 1                        # minus 'all'
    fe = pd.read_csv(bundle / "results/sparse_lab/dow_fe_ablation.csv")
    lags = sorted(int(v) for v in fe.n_lags.unique())
    n_dow = fe[fe.n_lags == 0].n_feat.unique()
    if len(n_dow) != 1:
        raise SystemExit(f"Dow feature count at n_lags = 0 not unique: {n_dow}")
    n_dow = int(n_dow[0])
    sys.path.insert(0, str(bundle / "src"))
    from data_loaders import DOW_DIR, FCC_CSV_CANDIDATES   # noqa: E402
    fcc_csv = next(p for p in FCC_CSV_CANDIDATES if p.exists())
    n_fcc = len([col for col in pd.read_csv(fcc_csv, nrows=0).columns if col != "Target"])
    dow_raw = pd.read_csv(DOW_DIR / "ImpurityDataset_Validation.csv")
    if dow_raw.shape[1] - 2 != n_dow:                         # Date + x1..x44 + y
        raise SystemExit(f"Dow raw file has {dow_raw.shape[1] - 2} variables, the ablation {n_dow}")
    step = pd.to_datetime(dow_raw["Date"]).diff().mode().iloc[0]
    if step != pd.Timedelta(hours=1):
        raise SystemExit(f"Dow process data step {step}, the figure says hourly")

    # ---------------- feedback ticks ----------------
    masks = fd.fcc_test_masks(bundle, FCC_PCTS, seed=42)
    n_win = int(round(SPAN_H / FCC_STEP_H))
    fcc_h = {p: np.flatnonzero(m[:n_win]) * FCC_STEP_H for p, m in masks.items()}
    tr = pd.read_csv(a.trace, parse_dates=["datetime"])
    t0 = pd.Timestamp(DOW_T0)
    w = tr[(tr.datetime >= t0) & (tr.datetime < t0 + pd.Timedelta(hours=SPAN_H))]
    dow_h = ((w.datetime - t0).dt.total_seconds() / 3600).values
    if not np.isclose(dow_h[0], 0.0):
        raise SystemExit(f"{DOW_T0} is not an assay time of the trace")

    # ---------------- figure ----------------
    cs.apply()
    fig = cs.figure(height_in=cs.FULL_W_IN * DH / DW)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, DW); ax.set_ylim(0, DH); ax.axis("off")
    inside = []                                              # (text, (x0, y0, x1, y1) of its card)

    def box(x, y, w_, h, fc, ec, lw=0.9, r=0.06, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w_, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                    zorder=z))

    def T(x, y, s, card=None, **k):
        k.setdefault("color", INK); k.setdefault("fontsize", BODY); k.setdefault("va", "center")
        k.setdefault("ha", "left")
        t = ax.text(x, y, s, zorder=5, **k)
        if card is not None:
            inside.append((t, card))
        return t

    def arrow(x1, y1, x2, y2, col=GREY, lw=1.1, ms=9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                     zorder=4, shrinkA=0, shrinkB=0))

    C = [(0.05, 1.80), (2.00, 1.75), (3.95, 1.80)]           # column x0, width

    # pipeline row
    py, ph = 2.98, 0.40
    labels = [r"Process variables $\mathbf{x}_t$", r"$\hat{y}^{\,\mathrm{base}}_t = M(\mathbf{x}_t)$",
              r"$\hat{y}^{\,\mathrm{final}}_t = \hat{y}^{\,\mathrm{base}}_t + \Delta_t$"]
    fills = [(VAR_FILL, VAR_EDGE), (VAR_FILL, VAR_EDGE), (FIXED_FILL, FIXED_EDGE)]
    for (x, w_), lab, (fc, ec) in zip(C, labels, fills):
        box(x, py, w_, ph, fc, ec, lw=1.1)
        T(x + w_ / 2, py + ph / 2, lab, card=(x, py, x + w_, py + ph), ha="center", fontsize=EQ)
    for i in range(2):
        arrow(C[i][0] + C[i][1] + 0.02, py + ph / 2, C[i + 1][0] - 0.02, py + ph / 2, col=INK)

    # cards
    cy, ch = 1.32, 1.52
    titles = ["Inputs and features", f"Base model $M$ ({len(bases)})", "Correction loop"]
    cards = []
    for (x, w_), t, (fc, ec) in zip(C, titles, fills):
        box(x, cy, w_, ch, "white", ec, lw=0.9)
        card = (x, cy, x + w_, cy + ch); cards.append(card)
        T(x + 0.08, cy + ch - 0.14, t, card=card, fontsize=TITLE, fontweight="bold")
        ax.plot([x + w_ / 2, x + w_ / 2], [cy + ch, py], color=ec, lw=0.9, zorder=0)

    # card 1: processes, lag depth, selectors
    x, w_ = C[0]; yy = cy + ch - 0.40
    for name, desc, col in [("Dow", f"{n_dow} variables, hourly", DOW_C), ("FCC", f"{n_fcc} variables, 10 min", FCC_C)]:
        ax.add_patch(Circle((x + 0.13, yy), 0.035, color=col, zorder=5))
        T(x + 0.21, yy, name, card=cards[0], fontweight="bold")
        T(x + 0.55, yy, desc, card=cards[0]); yy -= 0.23
    yy -= 0.1
    T(x + 0.08, yy, r"Lag depth $n_{\mathrm{lags}} \in \{" + ", ".join(map(str, lags)) + r"\}$", card=cards[0])
    yy -= 0.23
    T(x + 0.08, yy, f"{n_sel} variable-selection methods", card=cards[0])

    # card 2: model families as dot rows
    x, w_ = C[1]; yy = cy + ch - 0.42
    for key, name in FAMILIES:
        T(x + 0.08, yy, name, card=cards[1])
        for k in range(fam_n[key]):
            ax.add_patch(Circle((x + 1.08 + k * 0.115, yy), 0.042, color=cs.FAM[key], zorder=5))
        yy -= 0.22

    # card 3: the training-calibrated EMA, its update, and the gain sketch
    x, w_ = C[2]; yy = cy + ch - 0.40
    T(x + 0.08, yy, TCAL, card=cards[2], fontsize=SMALL); yy -= 0.19
    T(x + 0.08, yy, r"$\hat{\alpha}$ selected on training residuals", card=cards[2], color=GREY, fontsize=SMALL)
    yy -= 0.23
    T(x + 0.08, yy, r"$\Delta^{(j)} = \hat{\alpha}\, e_{\tau_j} + (1-\hat{\alpha})\,\Delta^{(j-1)}$", card=cards[2],
      fontsize=EQ)
    ins = fig.add_axes([(x + 0.30) / DW, (cy + 0.14) / DH, 1.40 / DW, 0.40 / DH])
    n = np.arange(1, 201)
    ins.plot(n, np.full(len(n), 0.6), color=FCC_C, lw=1.3)
    ins.plot(n, 1 / (n + 1), color=DEC_C, lw=1.3)
    ins.set_xscale("log"); ins.set_xlim(1, 200); ins.set_ylim(0, 0.8)
    ins.set_xticks([]); ins.set_yticks([]); ins.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    for s in ("top", "right"):
        ins.spines[s].set_visible(False)
    ins.spines["left"].set_color(LG); ins.spines["bottom"].set_color(LG); ins.patch.set_alpha(0)
    inside.append((ins.text(1.05, 0.64, "constant gain", fontsize=TINY, color=FCC_C, va="bottom"), cards[2]))
    inside.append((ins.text(7, 0.1, r"decreasing $1/(n{+}1)$", fontsize=TINY, color=DEC_C, va="bottom"), cards[2]))
    T(x + 0.15, cy + 0.34, "gain", card=cards[2], rotation=90, color=GREY, fontsize=TINY, ha="center")
    T(x + 1.0, cy + 0.075, r"returns $n$", card=cards[2], color=GREY, fontsize=TINY, ha="center")

    # feedback lane
    lx, ly, lw_, lh = 0.05, 0.06, 5.70, 1.12
    lane = (lx, ly, lx + lw_, ly + lh)
    box(lx, ly, lw_, lh, VAR_FILL, VAR_EDGE, lw=0.9)
    t = T(lx + 0.08, ly + lh - 0.14, "Returned laboratory labels", card=lane, fontsize=TITLE, fontweight="bold")
    fig.canvas.draw()
    x1 = t.get_window_extent().transformed(ax.transData.inverted()).x1
    T(x1 + 0.07, ly + lh - 0.14, "(feedback density)", card=lane, fontsize=TITLE)
    tx0, tx1 = 1.55, 5.55
    X = lambda h: tx0 + (tx1 - tx0) * h / SPAN_H              # noqa: E731
    tracks = [(f"FCC, {FCC_PCTS[0]:g}% retained", fcc_h[FCC_PCTS[0]], FCC_C),
              (f"FCC, {FCC_PCTS[1]:g}% retained", fcc_h[FCC_PCTS[1]], FCC_C),
              ("Dow, reconstructed", dow_h, DOW_C)]
    yy = ly + lh - 0.40
    for name, hrs, col in tracks:
        T(lx + 0.08, yy, name, card=lane, fontsize=SMALL)
        ax.plot([tx0, tx1], [yy, yy], color=LG, lw=0.8, zorder=2)
        for hh in hrs:
            ax.plot([X(hh), X(hh)], [yy - 0.06, yy + 0.06], color=col, lw=0.55 if len(hrs) > 20 else 1.4, zorder=3)
        yy -= 0.28
    arrow(C[2][0] + 0.85, ly + lh + 0.01, C[2][0] + 0.85, cy - 0.01, col=INK)
    T(C[2][0] + 0.78, (ly + lh + cy) / 2, r"returned residual $e_\tau = y_\tau - \hat{y}^{\,\mathrm{base}}_\tau$",
      fontsize=SMALL, ha="right")

    # every text inside its card
    fig.canvas.draw()
    bad = []
    for t, (x0, y0, x1, y1) in inside:
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        if bb.x0 < x0 + 0.02 or bb.x1 > x1 - 0.02 or bb.y0 < y0 + 0.01 or bb.y1 > y1 - 0.01:
            bad.append(f"{t.get_text()!r}: x {bb.x0:.2f}-{bb.x1:.2f} (card {x0:.2f}-{x1:.2f}), "
                       f"y {bb.y0:.2f}-{bb.y1:.2f} (card {y0:.2f}-{y1:.2f})")
    if bad:
        raise SystemExit("text outside its card:\n  " + "\n  ".join(bad))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_study_design.pdf")

    import hashlib
    trp = Path(a.trace)
    info = [fd.provenance(src, a.tag),
            f"trace: {trp}  sha256={hashlib.sha256(trp.read_bytes()).hexdigest()[:16]}",
            f"bases: {len(bases)}; per family: {fam_n}",
            f"selectors: {n_sel} ({sorted(m for m in fs.fs_method.unique() if m != 'all')})",
            f"lag depths: {lags}; Dow variables {n_dow} (dow_fe_ablation n_feat at n_lags 0 = raw file), hourly "
            f"(modal step {step}); FCC variables {n_fcc} ({fcc_csv.name})",
            "FCC ticks, canonical mask 42 (test seed 1042), first 48 h of the test period: "
            + "; ".join(f"{p:g}% {len(h)} labels" + (f" at {np.round(h, 2).tolist()} h" if len(h) < 10 else "")
                        for p, h in fcc_h.items()),
            f"Dow ticks, {DOW_T0} + 48 h: {len(dow_h)} assays at {np.round(dow_h, 2).tolist()} h"]
    (out / "fig_study_design.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[1:]))


if __name__ == "__main__":
    main()
