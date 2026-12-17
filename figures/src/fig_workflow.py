#!/usr/bin/env python3
"""Figure 2 (fig_workflow): workflow of Algorithm 1.

Drawn with the notation of Section 3 and Algorithm 1:
  - the EMA updates once per returned result, Delta^(j) = alpha-hat e_(tau_j) + (1 - alpha-hat) Delta^(j-1), and
    the correction is held between returns, Delta_t = Delta^(j(t));
  - the latest returned assay is sampled at tau_{j(t)} = t - k (k as defined in Section 3, eq. noleak);
  - the base families are those of Table 1 and Figure 1.
Every text is checked to sit inside its box.

    python fig_workflow.py <out dir> [--bundle DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import cep_figstyle as cs  # noqa: E402
import figdata as fd  # noqa: E402

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

TITLE, BODY, CHIP, EQ = 9.5, 9.0, 8.5, 10.0
INK, GREY = cs.INK, "#6E6E6E"
# stage bands: (fill, edge, label colour)
STAGES = [("#EEF5EC", "#9CC594", "#3D7A35"), ("#EAF1FA", "#93B2DA", "#2F5F9E"),
          ("#FCF0E4", "#E6B38A", "#B0601F"), ("#F1EEF7", "#B5A6D2", "#5E4A9A")]
FAM_ORDER = ["Linear", "Tree", "Hybrid", "Deep TS", "Recurrent"]
ORANGE, BLUE = "#C8641E", "#1F4E79"
TCAL = "Training-calibrated EMA corrector"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    a = ap.parse_args()
    src = fd.sources(a)
    fams = sorted({fd.FAMILY[b] for b in fd.cells(src).base_model.unique()}, key=FAM_ORDER.index)

    cs.apply()
    W = cs.FULL_W_IN
    H = 3.86
    fig = cs.figure(height_in=H)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    inside = []

    def box(x, y, w, h, fc, ec, lw=1.0, r=0.06, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                    zorder=z))
        return (x, y, x + w, y + h)

    def T(x, y, s, card=None, **k):
        k.setdefault("color", INK); k.setdefault("fontsize", BODY); k.setdefault("va", "center")
        k.setdefault("ha", "left")
        t = ax.text(x, y, s, zorder=6, **k)
        if card is not None:
            inside.append((t, card))
        return t

    def arrow(x1, y1, x2, y2, col=GREY, lw=1.2, ms=10):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                     zorder=4, shrinkA=0, shrinkB=0))

    # ---- stage bands ----
    m, gap, x_c = 0.03, 0.06, 1.42                      # margin, gap between bands, left edge of the content
    hs = [0.74, 0.96, 0.96, 0.96]
    ys, y = [], H - m
    for h in hs:
        y -= h; ys.append(y); y -= gap
    names = [("Stage 1", "Time context"), ("Stage 2", "Base prediction"), ("Stage 3", "Sparse-feedback\ncorrection"),
             ("Stage 4", "Fusion and\noutput")]
    bands = []
    for (fc, ec, lc), y0, h, (st, nm) in zip(STAGES, ys, hs, names):
        band = box(m, y0, W - 2 * m, h, fc, ec, lw=1.0, r=0.07, z=0)
        bands.append(band)
        T(m + 0.12, y0 + h / 2 + (0.2 if "\n" not in nm else 0.27), st, card=band, color=lc, fontsize=TITLE,
          fontweight="bold")
        T(m + 0.12, y0 + h / 2 - (0.1 if "\n" not in nm else 0.06), nm, card=band, fontsize=TITLE + 0.5,
          fontweight="bold", linespacing=1.05)

    def card(x, y0, w, h, ec, title, band):
        c = box(x, y0, w, h, "white", ec, lw=1.0)
        T(x + 0.09, y0 + h - 0.15, title, card=c, fontweight="bold")
        return c

    # ---- stage 1: time context ----
    y0, h = ys[0], hs[0]; ec, lc = STAGES[0][1], STAGES[0][2]
    yl = y0 + h * 0.48
    x0, x1 = 2.25, 6.45
    T(x0 - 0.1, yl, "Past", card=bands[0], ha="right", color=GREY, fontstyle="italic", fontweight="bold")
    T(x1 + 0.25, yl, "Future", card=bands[0], color=GREY, fontstyle="italic", fontweight="bold")
    arrow(x0, yl, x1 + 0.15, yl, col="#7D8790", lw=1.1)
    for xt in (2.75, 4.65, 6.1):
        ax.plot([xt, xt], [yl - 0.045, yl + 0.045], color="#7D8790", lw=1.0, zorder=3)
    xa, xb = 3.7, 5.4
    for xx, col, top, bottom in [(xa, ORANGE, "Latest assay returned", r"$\tau_{j(t)} = t-k$"),
                                 (xb, BLUE, "Current estimate", r"$t$")]:
        ax.add_patch(Circle((xx, yl), 0.07, fc="white", ec=col, lw=1.8, zorder=5))
        T(xx, yl + 0.19, top, card=bands[0], ha="center", fontweight="bold")
        T(xx, yl - 0.2, bottom, card=bands[0], ha="center", fontsize=EQ)
    av = box(5.85, yl - 0.31, 1.05, 0.24, "white", STAGES[1][1], lw=1.0, r=0.04, z=2)
    T(5.85 + 0.525, yl - 0.19, r"Available: $\mathbf{x}_t$", card=av, ha="center")

    # ---- stage 2: base prediction ----
    y0, h = ys[1], hs[1]; ec = STAGES[1][1]
    by, bh = y0 + 0.1, h - 0.2
    xA, wA, xB, wB, xC, wC = x_c, 1.30, x_c + 1.62, 2.13, x_c + 4.07, 1.68
    cA = card(xA, by, wA, bh, ec, "Current inputs", bands[1])
    T(xA + wA / 2, by + bh * 0.36, r"$\mathbf{x}_t$", card=cA, ha="center", fontsize=EQ)
    cB = card(xB, by, wB, bh, ec, r"Static base model $M$", bands[1])
    rows = [fams[:3], fams[3:]]
    cw, chh = 0.62, 0.2
    for r_, row in enumerate(rows):
        for i, f in enumerate(row):
            cx = xB + 0.09 + i * (cw + 0.04) + (0 if r_ == 0 else (cw + 0.04) / 2)
            cy = by + bh - 0.47 - r_ * (chh + 0.05)
            col = cs.FAM[f]
            chip = box(cx, cy, cw, chh, col + "22", col, lw=0.9, r=0.04, z=2)
            T(cx + cw / 2, cy + chh / 2, f, card=chip, ha="center", fontsize=CHIP)
    cC = card(xC, by, wC, bh, ec, "Base prediction", bands[1])
    T(xC + wC / 2, by + bh * 0.36, r"$\hat{y}^{\,\mathrm{base}}_t = M(\mathbf{x}_t)$", card=cC, ha="center", fontsize=EQ)
    for xs_, xe_ in [(xA + wA, xB), (xB + wB, xC)]:
        arrow(xs_ + 0.04, by + bh / 2, xe_ - 0.04, by + bh / 2)

    # ---- stage 3: sparse-feedback correction ----
    y0, h = ys[2], hs[2]; ec, lc = STAGES[2][1], STAGES[2][2]
    by, bh = y0 + 0.1, h - 0.2
    xA, wA, xB, wB, xC, wC = x_c, 1.02, x_c + 1.30, 1.72, x_c + 3.30, 2.45
    cA = card(xA, by, wA, bh, ec, "Lab assay", bands[2])
    T(xA + wA / 2, by + bh * 0.36, r"$y_{\tau_j}$", card=cA, ha="center", fontsize=EQ)
    cB = card(xB, by, wB, bh, ec, "Residual at return", bands[2])
    T(xB + wB / 2, by + bh * 0.36, r"$e_{\tau_j} = y_{\tau_j} - \hat{y}^{\,\mathrm{base}}_{\tau_j}$", card=cB,
      ha="center", fontsize=EQ)
    cC = card(xC, by, wC, bh, ec, TCAL, bands[2])
    T(xC + wC / 2, by + bh * 0.53, r"$\Delta^{(j)} = \hat{\alpha}\,e_{\tau_j} + (1-\hat{\alpha})\,\Delta^{(j-1)}$",
      card=cC, ha="center", fontsize=EQ)
    sub = box(xC + 0.1, by + 0.07, wC - 0.2, 0.22, "#FBE3CF", ec, lw=0.9, r=0.04, z=2)
    T(xC + wC / 2, by + 0.18, r"$\hat{\alpha}$ selected on training residuals", card=sub, ha="center", color=lc,
      fontsize=CHIP)
    for xs_, xe_ in [(xA + wA, xB), (xB + wB, xC)]:
        arrow(xs_ + 0.04, by + bh / 2, xe_ - 0.04, by + bh / 2)

    # ---- stage 4: fusion and output ----
    y0, h = ys[3], hs[3]; ec, lc = STAGES[3][1], STAGES[3][2]
    by, bh = y0 + 0.08, 0.56
    xA, wA, xC, wC = x_c, 1.68, x_c + 3.32, 2.43
    cA = card(xA, by, wA, bh, ec, "Base prediction", bands[3])
    T(xA + wA / 2, by + bh * 0.33, r"$\hat{y}^{\,\mathrm{base}}_t$", card=cA, ha="center", fontsize=EQ)
    cC = card(xC, by, wC, bh, ec, "Corrected estimate", bands[3])
    T(xC + wC / 2, by + bh * 0.33, r"$\hat{y}^{\,\mathrm{final}}_t = \hat{y}^{\,\mathrm{base}}_t + \Delta_t$", card=cC,
      ha="center", fontsize=EQ)
    xo, yo = (xA + wA + xC) / 2, by + bh / 2
    ax.add_patch(Circle((xo, yo), 0.13, fc="white", ec=lc, lw=1.6, zorder=5))
    T(xo, yo + 0.005, "+", ha="center", fontsize=13, fontweight="bold", color=lc)
    arrow(xA + wA + 0.04, yo, xo - 0.15, yo)
    arrow(xo + 0.15, yo, xC - 0.04, yo)
    bb = box(xo - 0.88, y0 + h - 0.3, 1.76, 0.24, "white", STAGES[2][1], lw=1.0, r=0.04, z=2)
    T(xo, y0 + h - 0.18, r"Bias correction  $\Delta_t = \Delta^{(j(t))}$", card=bb, ha="center")
    arrow(xo, y0 + h - 0.31, xo, yo + 0.15, col=GREY, lw=1.0, ms=8)

    fig.canvas.draw()
    bad = []
    for t, (bx0, by0, bx1, by1) in inside:
        e = t.get_window_extent().transformed(ax.transData.inverted())
        if e.x0 < bx0 + 0.02 or e.x1 > bx1 - 0.02 or e.y0 < by0 + 0.01 or e.y1 > by1 - 0.01:
            bad.append(f"{t.get_text()!r}: x {e.x0:.2f}-{e.x1:.2f} (box {bx0:.2f}-{bx1:.2f}), "
                       f"y {e.y0:.2f}-{e.y1:.2f} (box {by0:.2f}-{by1:.2f})")
    if bad:
        raise SystemExit("text outside its box:\n  " + "\n  ".join(bad))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_workflow.pdf")
    info = [fd.provenance(src, a.tag),
            f"families (canonical CSVs): {fams}",
            "notation: Section 3 and Algorithm 1 of the manuscript (eq. ema, eq. noleak); schematic, no plotted data"]
    (out / "fig_workflow.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[1:]))


if __name__ == "__main__":
    main()
