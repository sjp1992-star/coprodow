"""Print-size figure style.

A figure is drawn at exactly the width it is printed at (\\textwidth of the elsarticle 5p layout, 522 pt =
7.22 in), so a font size in a script is the printed size and the 8 pt minimum can be checked directly
(font_audit.py).  apply(width_frac=0.8) draws for 0.8 \\textwidth instead.

Style: Arial / Liberation Sans, DejaVu Sans maths, no top/right spines, one colour per model family.

    import cep_figstyle as cs
    cs.apply()
    fig = cs.figure(height_in=6.0)
    ...
    cs.save(fig, "fig_band_collapse.pdf")      # stops if the width or any text is off
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_PT = 522.0                       # elsarticle 5p \textwidth, measured
PT_PER_IN = 72.27
MIN_PT = 8.0
HERE = Path(__file__).resolve().parent
WIDTH_FRAC = 1.0
FULL_W_IN = WIDTH_FRAC * TEXTWIDTH_PT / PT_PER_IN

FAM = {"Linear": "#3775BA", "Tree": "#2E9E8F", "Hybrid": "#E28E2C", "Deep TS": "#9A4D8E", "Recurrent": "#B64342"}
INK, GREY, LGREY = "#272727", "#8F8F8F", "#BDBDBD"
EMA, CONST, FAIL, ORANGE = "#1F4E79", "#7E9CC4", "#C0392B", "#D55E00"

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "legend.title_fontsize": 8.5, "figure.titlesize": 9.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "lines.linewidth": 1.4,
    "savefig.bbox": None, "savefig.pad_inches": 0.0, "savefig.dpi": 300,
}


def apply(width_frac: float | None = None):
    """Set the style; width_frac changes the printed width (1.0 = \\textwidth)."""
    global WIDTH_FRAC, FULL_W_IN
    if width_frac is not None:
        WIDTH_FRAC = width_frac
        FULL_W_IN = WIDTH_FRAC * TEXTWIDTH_PT / PT_PER_IN
    plt.rcParams.update(STYLE)
    return FULL_W_IN


def figure(height_in: float, width_in: float | None = None):
    return plt.figure(figsize=(width_in or FULL_W_IN, height_in))


def panel_label(fig, ax, text, dx=-0.0, dy=0.0, x=None):
    """Bold panel letter at the top-left corner of ax, in figure coordinates."""
    fig.canvas.draw()
    p = ax.get_position()
    fig.text(x if x is not None else p.x0 + dx, p.y1 + 0.012 + dy, text, fontsize=11, fontweight="bold",
             ha="left", va="bottom")


def fit_gridspec(fig, gs, pad_in: float = 0.03, top_reserve_in: float = 0.0, iters: int = 6):
    """Move the outer GridSpec's edges so that everything drawn (tick labels, axis labels, texts) lies inside
    the canvas with pad_in to spare, the canvas size staying fixed.  top_reserve_in keeps a strip free at
    the top, e.g. for a figure legend."""
    for _ in range(iters):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        W, H = fig.get_size_inches()
        dl = pad_in - bb.x0
        dr = bb.x1 - (W - pad_in)
        db = pad_in - bb.y0
        dt = bb.y1 - (H - pad_in - top_reserve_in)
        if max(abs(dl), abs(dr), abs(db), abs(dt)) < 0.005:
            break
        gs.update(left=gs.left + dl / W, right=gs.right - dr / W, bottom=gs.bottom + db / H, top=gs.top - dt / H)


def save(fig, path, check: bool = True, png: bool = True):
    """Save at the drawn size (no cropping), then audit the PDF at its printed width."""
    path = Path(path)
    fig.savefig(path)
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    if check and path.suffix == ".pdf":
        try:
            import pdfplumber  # noqa: F401
            py = sys.executable
        except ImportError:                      # e.g. a venv without pdfplumber: use the system Python
            py = shutil.which("python3") or sys.executable
        r = subprocess.run([py, str(HERE / "font_audit.py"), str(path), "--min", str(MIN_PT),
                            "--width-frac", str(WIDTH_FRAC), "--textwidth-pt", str(TEXTWIDTH_PT)], capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode:
            print(r.stderr.strip())
            raise SystemExit(f"{path}: text below {MIN_PT} pt at printed size")
    return path
