#!/usr/bin/env python3
"""Font sizes of figure PDFs at their size in the printed article.

    python font_audit.py <fig.pdf> [...] [--width-frac 0.8] [--textwidth-pt 522] [--min 8] [--md out.md]

The effective size of each glyph is its size in the PDF times (insertion width / PDF
page width).  Insertion width = width-frac x \\textwidth (elsarticle 5p: 522 TeX pt).
A run of glyphs is a probable sub/superscript, reported separately, when it touches a glyph at least 1.3 x its
size (the "2" of R^2, "base" of y^base: mathtext sets scripts at 0.7 x).  Everything else is main text, however
small, so a small stand-alone label is not excused.  Rotated glyphs (y-axis labels) are sized by their box across
the baseline, and their runs follow the text direction.  Exit code 1 if any figure's main text is below --min.
"""
import argparse
import collections
import sys

import pdfplumber

def glyph_size(ch):
    """Font size of one glyph in PDF units.  pdfminer's "size" is the height of the glyph box, which for
    text rotated by 90 degrees (y-axis labels) is the advance width, not the font size; for such glyphs
    the font size is the box's horizontal extent."""
    if ch.get("upright", True):
        return ch["size"]
    a, b, c, d = ch["matrix"][:4]
    return (ch["x1"] - ch["x0"]) if abs(c) > abs(d) else ch["size"]


def script_flags(chars, sizes):
    """True for glyphs in a run (same size, touching) that touches a glyph >= 1.3 x larger."""
    n = len(chars)
    def touch(i, j):
        a, b = chars[i], chars[j]
        up = a.get("upright", True)
        if up != b.get("upright", True):
            return False
        em = max(sizes[i], sizes[j]) / SCALE
        gx = max(a["x0"], b["x0"]) - min(a["x1"], b["x1"])           # < 0 when the boxes overlap in x
        gy = max(a["top"], b["top"]) - min(a["bottom"], b["bottom"])
        along, across = (gx, gy) if up else (gy, gx)                 # rotated text runs along y
        return along < 0.35 * em and across < 0.25 * em
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    nb = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if touch(i, j):
                nb[i].append(j); nb[j].append(i)
                if abs(sizes[i] - sizes[j]) < 0.05:
                    parent[find(i)] = find(j)
    big = collections.defaultdict(bool)
    for i in range(n):
        if any(sizes[j] >= 1.3 * sizes[i] for j in nb[i]):
            big[find(i)] = True
    return [big[find(i)] for i in range(n)]


ap = argparse.ArgumentParser()
ap.add_argument("pdfs", nargs="+")
ap.add_argument("--width-frac", type=float, default=0.8)
ap.add_argument("--textwidth-pt", type=float, default=522.0)
ap.add_argument("--min", type=float, default=8.0)
ap.add_argument("--md", default=None)
a = ap.parse_args()
W = a.width_frac * a.textwidth_pt * 72 / 72.27          # TeX pt -> PDF bp
lines = [f"Insertion width {a.width_frac} x \\textwidth = {W:.1f} bp; threshold {a.min} pt.", "",
         "| Figure | PDF width (bp) | scale | glyphs | most common size (pt) | main text < min | smallest main-text size | probable scripts |",
         "|---|---|---|---|---|---|---|---|"]
bad = False
for f in a.pdfs:
    with pdfplumber.open(f) as pdf:
        pg = pdf.pages[0]
        s = SCALE = W / pg.width
        chars = [ch for ch in pg.chars if ch["text"].strip()]
        eff = [round(glyph_size(ch) * s, 1) for ch in chars]
    if not eff:
        lines.append(f"| {f} | {pg.width:.0f} | {s:.3f} | 0 | (no text; outlined?) | | | |")
        continue
    cnt = collections.Counter(eff)
    mode = cnt.most_common(1)[0][0]
    flag = script_flags(chars, [glyph_size(ch) * s for ch in chars])
    main = [e for e, fl in zip(eff, flag) if not fl]
    scripts = [e for e, fl in zip(eff, flag) if fl]
    below = sum(e < a.min for e in main)
    bad |= below > 0
    lines.append(f"| {f} | {pg.width:.0f} | {s:.3f} | {len(eff)} | {mode} | {below} ({100 * below / len(main):.0f}%) | "
                 f"{min(main)} | {len(scripts)} (min {min(scripts) if scripts else '-'}) |")
out = "\n".join(lines)
print(out)
if a.md:
    open(a.md, "w").write(out + "\n")
sys.exit(1 if bad else 0)
