"""Canonical CEP visual style for all manuscript figures.

This module is the single source of truth for matplotlib style choices
in the CEP submission. Every figure-generation script in this repo
(`make_*_figures.py`, `make_phase_diagram.py`, etc.) should call
`apply_cep_style()` once at module load and import `CEP_PALETTE` for
per-model color assignment.

Style rules fixed on 2026-05-09 (the constants and helpers
below).

Color palette: Wong (2011) "Points of view: Color blindness",
*Nature Methods* 8:441 — colorblind-safe, prints cleanly in greyscale,
distinguishable under deuteranopia/protanopia. Adapted for our 6-base
soft-sensor grid by mapping the most-common base (Ridge) to the most-
recognizable hue (blue) and the rarest (iTransformer) to the highest-
contrast remaining (sky blue), avoiding the matplotlib-default cyan
that fails contrast tests on white.

Usage:
    from figure_style import apply_cep_style, CEP_PALETTE
    apply_cep_style()
    ax.plot(x, y, color=CEP_PALETTE["Ridge"], label="Ridge")
"""
from __future__ import annotations

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

# 6-base model colors (Wong 2011 colorblind-safe).
CEP_PALETTE: dict[str, str] = {
    "Ridge":        "#0072B2",  # blue
    "HistGBDT":     "#E69F00",  # orange
    "KSF-Net":      "#009E73",  # bluish green
    "PatchTST":     "#CC79A7",  # reddish purple
    "TSMixer":      "#D55E00",  # vermillion
    "iTransformer": "#56B4E9",  # sky blue
    # 2-class (used by phase_diagram.pdf and similar comparison figures):
    "comparison":   "#555555",  # dark grey for baseline / persistence
    "main":         "#D7301F",  # red-orange (ColorBrewer YlOrRd-7 step 5) for proposed
    # Neutrals (for accent lines, k* markers, etc.):
    "neutral_dark":  "#000000",
    "neutral_grey":  "#888888",
}

# Aliases for case-insensitive lookup (some CSVs use lowercase).
_PALETTE_LOWER = {k.lower(): v for k, v in CEP_PALETTE.items()}


def palette_for(name: str) -> str:
    """Look up a color by model name, case-insensitive.

    Falls back to a neutral grey if the name is not a known base model;
    callers should treat a fallback hit as a sign that they passed a
    non-canonical name (e.g., "lightgbm" instead of "HistGBDT").
    """
    if name in CEP_PALETTE:
        return CEP_PALETTE[name]
    return _PALETTE_LOWER.get(name.lower(), CEP_PALETTE["neutral_grey"])


# ---------------------------------------------------------------------------
# rcParams
# ---------------------------------------------------------------------------

def apply_cep_style() -> None:
    """Apply CEP / Elsevier-Pergamon house matplotlib style. Idempotent.

    Call once per figure-generation script, before any plotting calls.
    Safe to call multiple times.
    """
    plt.rcParams.update({
        # ---- Fonts (serif, Times-like; matches Elsevier body) ----
        # STIX is a Times-compatible family bundled with matplotlib, so text
        # AND math render in the same serif face (no DejaVu-text / CM-math
        # mismatch). Computer Modern Roman is not installed on the build
        # machine, which previously forced that clash.
        "font.family":      "serif",
        "font.serif":       ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",        # STIX math, matches the STIX text face
        "font.size":         9,            # CEP body ~9-10pt
        "axes.titlesize":   10,
        "axes.labelsize":    9,
        "legend.fontsize":   8,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "figure.titlesize": 10,

        # ---- Lines + markers ----
        "lines.linewidth":   1.4,
        "lines.markersize":  4,
        "axes.linewidth":    0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size":  3.0,
        "ytick.major.size":  3.0,

        # ---- Grid + spines (open-spine modern style) ----
        "axes.grid":         True,
        "grid.alpha":        0.30,
        "grid.linewidth":    0.4,
        "grid.linestyle":    ":",
        "axes.spines.top":   False,
        "axes.spines.right": False,

        # ---- Legend ----
        "legend.frameon":      False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.4,

        # ---- PDF output ----
        "pdf.fonttype":     42,            # embedded TrueType (editor compatibility)
        "ps.fonttype":      42,
        "savefig.bbox":     "tight",
        "savefig.dpi":      300,
    })


# ---------------------------------------------------------------------------
# CEP figure dimensions (inches)
# ---------------------------------------------------------------------------
# CEP single-column = 8.4 cm = 3.31 in
# CEP two-column / page-wide = 17.4 cm = 6.85 in

FIG_SINGLE_COL  = (3.3, 2.4)   # single-panel, single column
FIG_PAGE_WIDE   = (6.8, 3.6)   # single-panel, page-wide
FIG_TWO_PANEL   = (6.8, 3.0)   # two side-by-side panels, page-wide
FIG_THREE_PANEL = (6.8, 2.6)   # three side-by-side panels, page-wide
FIG_GRID_2X2    = (6.8, 5.4)   # 2x2 panel grid, page-wide
