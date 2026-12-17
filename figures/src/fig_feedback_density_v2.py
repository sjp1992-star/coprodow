#!/usr/bin/env python3
"""Figure 5 (fig_feedback_density_v2): feedback density sets deployed accuracy.

Every number comes from the result files through figdata.py, on the bases and masks named in the caption:
  (a) FCC static and corrected means (Table 4), per-base corrected seed means and static range: the three canonical
      masks.  FCC persistence: the full-precision persistence R2 of the canonical masks (--fullprec-classical,
      written by prep_fullprec_inputs.py); persistence depends on the mask only, and every FCC cell's 5-decimal
      persistence is checked to be that value rounded.  Dow: means over the valid bases (Table 1), persistence,
      mean gap (result CSV) and its interquartile range (scored assays through the loader; needs the Dow data).
  (b) MSE reduction relative to persistence: FCC, the classical base set (--skill-bases, default nine) over ten
      masks, from the full-precision run (--fullprec-classical, --fullprec-repeats); Dow, HistGBDT with every k-th
      assay returning, at the realised mean gap between returned assays.
  (c) deployed band (FccBandRet<r>, BandWidthDow, BandWidthDowClassical).
  (d) mean selected alpha (agg_fcc_alpha_at_ret, AlphaDowMeanWeight); grid maximum read from arrc.py.
The .txt beside the figure also gives the panel (b) values from the 5-decimal result CSVs, for comparison.

    python fig_feedback_density_v2.py <out dir> --fullprec-classical CSV --fullprec-repeats CSV --fullprec-csv CSV
                                      [--bundle DIR] [--fcc-deep CSV] [--dow-deep CSV] [--skill-bases nine] [--tag TEXT]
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
import figdata as fd  # noqa: E402

import matplotlib as mpl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FCC_C, DOW_C = cs.EMA, cs.ORANGE
RANGE_C, GAIN_C, GAIN_TXT = "#E4E4E4", "#9DB7D9", "#5A7BA6"
QUELHAS_PHI = 0.5          # fixed smoothing coefficient of the cited design (quelhas2010biasupdating), Sec. 5
THIN_K = (1, 2, 3, 4, 6)   # thinning factors of the Dow thinning run


def logx(ax, gaps=None, rets=None):
    ax.set_xscale("log"); ax.set_xlim(0.2, 70)
    ax.set_xticks([0.3, 1, 3, 10, 30]); ax.set_xticklabels(["0.3", "1", "3", "10", "30"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if gaps is not None:
        t = ax.secondary_xaxis("top")
        t.set_xticks(gaps); t.set_xticklabels([f"{r:g}%" for r in rets])
        t.tick_params(labelsize=8.5, colors=cs.GREY); t.spines["top"].set_color(cs.LGREY)
        t.set_xlabel("FCC label retention", fontsize=9, color=cs.GREY, labelpad=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    fd.add_source_args(ap)
    ap.add_argument("--skill-bases", choices=sorted(fd.BASE_SETS), default="nine",
                    help="classical base set of panel (b), as build_revision_numbers.py --bases")
    ap.add_argument("--fullprec-classical", required=True, help="prep_fullprec_inputs.py: masks 42/52/62")
    ap.add_argument("--fullprec-repeats", required=True, help="prep_fullprec_inputs.py: masks 72..132")
    ap.add_argument("--fullprec-csv", required=True,
                    help="verification/fcc_classical_ext_all10_10masks_fullprec.csv (checked, sha256 in the txt)")
    a = ap.parse_args()
    src = fd.sources(a)
    c = fd.cells(src)
    pb = fd.per_base(c)

    # ---------------- data ----------------
    t4 = fd.per_retention(c)                                   # Table 4, 50% first
    RET = t4.index.values
    GAP = t4.gap_h.values
    pbr = fd.per_base_retention(c, pb)
    val = pbr[pbr.valid]
    dep = {r: val[val.param == r].corrected.values for r in RET}
    st_lo = np.array([val[val.param == r].static.min() for r in RET])
    st_hi = np.array([val[val.param == r].static.max() for r in RET])
    BAND = np.array([dep[r].max() - dep[r].min() for r in RET])
    # v2: FCC persistence at full precision, checked against every FCC cell of the figure and the source CSV
    fpc = pd.read_csv(a.fullprec_classical)
    fpc = fpc[(fpc["mode"] == fd.MODE) & (fpc.schedule == "random_uniform") & (fpc.D_steps == 0)]
    pm = fpc.groupby(["seed", "param"]).persistence_r2
    if (pm.max() - pm.min()).max() > 0:
        raise SystemExit("full-precision persistence differs between bases of one mask")
    per_mask = pm.first().astype(float).rename("fp").reset_index()
    per_mask["param"] = per_mask["param"].astype(float)
    src_fp = pd.read_csv(a.fullprec_csv)
    src_fp = src_fp[(src_fp.process == "fcc") & (src_fp.schedule == "random_uniform") & (src_fp.D_steps == 0)]
    chk = per_mask.merge(src_fp.groupby(["seed", "param"]).persistence_r2.first().rename("src").reset_index()
                         .astype({"param": float}), on=["seed", "param"], how="left")
    if chk.src.isna().any() or (chk.src != chk.fp).any():
        raise SystemExit("--fullprec-classical persistence is not that of --fullprec-csv")
    fcells = c[c.process == "FCC"].merge(per_mask, on=["seed", "param"], how="left", validate="many_to_one")
    if fcells.fp.isna().any():
        raise SystemExit("an FCC cell has no full-precision persistence for its mask")
    same = np.isclose(fcells.persistence, fcells.fp, rtol=0, atol=1e-12) | \
        np.isclose(fcells.persistence, np.round(fcells.fp, 5), rtol=0, atol=1e-12)
    if not same.all():
        raise SystemExit(f"{(~same).sum()} FCC cells have a persistence other than their mask's (another mask?)")
    if set(map(tuple, fcells[["seed", "param"]].drop_duplicates().values)) != set(map(tuple, per_mask[["seed", "param"]].values)):
        raise SystemExit("the figure's FCC masks and the full-precision masks differ")
    PERS_SRC = sorted(fcells.src.unique())
    PERS = per_mask.groupby("param").fp.mean().reindex(RET).values
    tm = fd.ten_masks(dict(fcc_classical=Path(a.fullprec_classical), fcc_repeats=Path(a.fullprec_repeats)),
                      a.skill_bases).reindex(RET)
    tm_v1 = fd.ten_masks(src, a.skill_bases).reindex(RET)        # v1's inputs, for the txt only
    dow_pers = float(fd.persistence(c, "Dow").iloc[0])
    dow_stat, dow_dep = fd.mean_valid(pb, "Dow", "static"), fd.mean_valid(pb, "Dow", "corrected")
    dow_band_all, dow_band_cl = fd.band(pb, "Dow"), fd.band(pb, "Dow", fd.CLASSICAL_HYBRID)
    dv = c[(c.process == "Dow") & fd._valid_unrounded(c)]
    dow_alpha = float(dv.alpha.mean())
    dow_gap_csv = c[(c.process == "Dow") & (c.src == "dow_classical")].gap_h.unique()
    t_dow = fd.dow_assay_times(a.bundle)
    g1 = fd.returned_gaps(t_dow, 1)
    DOW_GAP, DOW_Q = float(g1.mean()), tuple(np.percentile(g1, [25, 75]))
    if len(dow_gap_csv) != 1 or abs(dow_gap_csv[0] - DOW_GAP) > 6e-4:
        raise SystemExit(f"Dow mean gap: loader {DOW_GAP:.4f} h, result CSV {dow_gap_csv}")
    thin = fd.dow_thinning(src)
    thin_gap = np.array([fd.returned_gaps(t_dow, k).mean() for k in thin.index])
    grid_max = max(fd.alpha_grid(a.bundle))

    # ---------------- figure ----------------
    cs.apply()
    fig = cs.figure(height_in=5.9)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1], hspace=0.62, wspace=0.3, left=0.08, right=0.98, top=0.86,
                          bottom=0.08)
    axA = fig.add_subplot(gs[:, 0]); axS = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, 1]); axC = fig.add_subplot(gs[2, 1])
    rng = np.random.default_rng(0)
    top = [i for i, r in enumerate(RET) if r in (50, 10, 5, 1)]

    # (a) accuracy vs feedback gap
    ax = axA; logx(ax, GAP[top], RET[top])
    ax.fill_between(GAP, st_lo, st_hi, color=RANGE_C, lw=0, zorder=0.5)
    ax.fill_between(GAP, t4.static, t4.corrected, color=GAIN_C, alpha=0.35, lw=0, zorder=1)
    for g, r in zip(GAP, RET):
        j = np.exp(rng.uniform(-0.07, 0.07, len(dep[r])))
        ax.scatter(g * j, dep[r], s=9, color=FCC_C, alpha=0.55, lw=0, zorder=2)
    ax.plot(GAP, t4.corrected, "-o", color=FCC_C, ms=5, lw=1.8, zorder=3)
    ax.plot(GAP, t4.static, "-o", color=cs.GREY, mfc="white", ms=5, lw=1.4, zorder=3)
    ax.plot(GAP, PERS, "--o", color=cs.INK, mfc="white", ms=4, lw=1.3, zorder=3.5)
    ax.scatter(DOW_GAP, dow_pers, s=40, marker="D", facecolor="white", edgecolor=cs.INK, lw=1.2, zorder=4.5)
    for yv, fc in [(dow_dep, DOW_C), (dow_stat, "white")]:
        ax.plot(DOW_Q, [yv, yv], color=DOW_C, lw=1.2, zorder=3)
        ax.scatter(DOW_GAP, yv, s=46, marker="D", facecolor=fc, edgecolor=DOW_C, lw=1.3, zorder=4)
    ax.annotate("", xy=(DOW_GAP * 1.45, dow_dep), xytext=(DOW_GAP * 1.45, dow_stat),
                arrowprops=dict(arrowstyle="->", color=DOW_C, lw=1.2))
    ax.text(DOW_GAP * 1.55, dow_stat + 0.35 * (dow_dep - dow_stat), f"+{dow_dep - dow_stat:.2f}", color=DOW_C,
            fontsize=9, fontweight="bold", va="center")
    for i, frac in ((0, 0.5), (len(RET) - 1, 0.75)):               # FCC gain at the densest and sparsest level;
        ax.text(GAP[i] * (1.12 if i == 0 else 1.2),                # at 1% above the persistence marker
                t4.static.iloc[i] + frac * (t4.corrected.iloc[i] - t4.static.iloc[i]),
                f"+{t4.gain.iloc[i]:.2f}", color=FCC_C, fontsize=9, fontweight="bold", ha="left", va="center")
    ax.text(1.6, 0.66, "correction gain", color=GAIN_TXT, fontsize=9, style="italic", ha="center")
    ax.set_ylim(-0.02, 1.04); ax.set_ylabel(r"Test $R^2$")
    ax.set_xlabel("Mean gap between returned labels (h)")

    # (b) reduction in MSE of the corrected models relative to persistence
    ax = axS; logx(ax)
    ax.axhline(0, color=cs.LGREY, lw=0.8)
    ax.plot(tm.gap_h, tm.skill, "-o", color=FCC_C, ms=4.5, lw=1.6, zorder=3)
    ax.plot(thin_gap, thin.skill, ":D", color=DOW_C, ms=4.5, lw=1.0, zorder=3)
    ax.text(thin_gap[-1], thin.skill.iloc[-1] + 8, "Dow, thinned", color=DOW_C, fontsize=8, ha="right", va="bottom")
    ax.text(65, -10, "0 = no gain over persistence", color=cs.GREY, fontsize=8, va="bottom", ha="right")
    lo = min(-12, 5 * np.floor(min(tm.skill.min(), thin.skill.min()) / 5) - 4)
    ax.set_ylim(lo, 72); ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("MSE reduction vs\npersistence (%)", linespacing=1.1)
    ax.set_xlabel("Mean gap (h)")

    # (c) deployed band width
    ax = axB; logx(ax)
    ax.set_yscale("log")
    ax.plot(GAP, BAND, "-o", color=FCC_C, ms=4.5, lw=1.6, zorder=3)
    for i in (0, len(RET) - 1):
        first = i == 0
        ax.annotate(f"{BAND[i]:.3f}", (GAP[i], BAND[i]), xytext=(8, -2) if first else (0, -11),
                    textcoords="offset points", color=FCC_C, fontsize=8.5, ha="left" if first else "center", va="center")
    for yv, fc, lab in [(dow_band_all, "white", "Dow, all valid"), (dow_band_cl, DOW_C, "Dow, classical")]:
        ax.plot(DOW_Q, [yv, yv], color=DOW_C, lw=1.2)
        ax.scatter(DOW_GAP, yv, s=40, marker="D", facecolor=fc, edgecolor=DOW_C, lw=1.2, zorder=4)
        ax.text(DOW_Q[0] * 0.9, yv, lab, color=DOW_C, fontsize=8, ha="right", va="center")
    ax.set_ylim(0.0022, 0.6); ax.set_yticks([0.01, 0.03, 0.1, 0.3]); ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylabel("Deployed band\n" + r"(max $-$ min $R^2$)", linespacing=1.1)
    ax.set_xlabel("Mean gap (h)")

    # (d) selected smoothing weight
    ax = axC; logx(ax)
    ax.axhline(grid_max, color=cs.LGREY, lw=0.8, ls=(0, (3, 2)))
    ax.text(70, grid_max + 0.005, "grid max", fontsize=8, color=cs.GREY, ha="right", va="bottom")
    ax.axhline(QUELHAS_PHI, color=cs.LGREY, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(0.23, QUELHAS_PHI + 0.005, r"fixed $\phi = 1/2$", fontsize=8, color=cs.GREY, va="bottom")
    ax.plot(GAP, t4.alpha, "-o", color=FCC_C, ms=4.5, lw=1.6, zorder=3)
    ax.plot(DOW_Q, [dow_alpha] * 2, color=DOW_C, lw=1.2)
    ax.scatter(DOW_GAP, dow_alpha, s=40, marker="D", color=DOW_C, zorder=4)
    ax.set_ylim(0.4, 1.02); ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(r"Selected $\hat{\alpha}$")
    ax.set_xlabel("Mean gap (h)")

    cs.fit_gridspec(fig, gs, pad_in=0.03, top_reserve_in=0.42)
    for ax, s in zip([axA, axS, axB, axC], "abcd"):
        cs.panel_label(fig, ax, s, dx=-0.1, x=0.004 if s == "a" else None)
    h = [Line2D([], [], marker="o", color=FCC_C, ms=5, lw=1.6, label="FCC, + correction"),
         Line2D([], [], marker="o", color=cs.GREY, mfc="white", ms=5, lw=1.2, label="FCC, static"),
         mpl.patches.Patch(color=RANGE_C, label="FCC static range"),
         Line2D([], [], color=cs.INK, ls="--", marker="o", mfc="white", ms=4, lw=1.3, label="Persistence (no model)"),
         Line2D([], [], marker="D", ls="", color=DOW_C, ms=5.5, label="Dow, + correction"),
         Line2D([], [], marker="D", ls="", mfc="white", mec=DOW_C, ms=5.5, label="Dow, static"),
         Line2D([], [], color=DOW_C, lw=1.2, label="Dow gap IQR")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.997), fontsize=8.5, handletextpad=0.4,
               columnspacing=1.2)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs.save(fig, out / "fig_feedback_density_v2.pdf")

    f3 = lambda v: "[" + ", ".join(f"{x:.3f}" for x in v) + "]"      # noqa: E731
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
    info = [fd.provenance(src, a.tag, fd.SRC_KEYS + fd.EXTRA_KEYS)
            + f"fullprec_classical: {a.fullprec_classical}  sha256={sha(a.fullprec_classical)}\n"
            + f"fullprec_repeats: {a.fullprec_repeats}  sha256={sha(a.fullprec_repeats)}\n"
            + f"fullprec_csv: {a.fullprec_csv}  sha256={sha(a.fullprec_csv)}\n"
            + "v2: (a) FCC persistence line and (b) FCC MSE reductions from the fullprec files; everything else from "
              "the sources above, as v1\n",
            f"retention (%): {[f'{r:g}' for r in RET]}",
            f"(a) mean gap (h), canonical masks: {f3(GAP)}",
            f"(a) Table 4 static: {f3(t4.static)}  corrected: {f3(t4.corrected)}  gain: {f3(t4.gain)}  "
            f"bases: {sorted(set(t4.n_bases))}",
            f"(a) static range over valid bases: lo {f3(st_lo)}  hi {f3(st_hi)}",
            f"(a) FCC persistence, canonical masks (full precision): {f3(PERS)}  7 decimals: "
            f"{[round(x, 7) for x in PERS]}  checked against {len(fcells)} cells of {PERS_SRC}",
            f"(a) Dow: static {dow_stat:.3f}, corrected {dow_dep:.3f} (valid-base means of Table 1), persistence "
            f"{dow_pers:.4f}, mean gap {DOW_GAP:.3f} h, IQR {DOW_Q[0]:.3f}-{DOW_Q[1]:.3f} h, median "
            f"{np.median(g1):.3f} h over {len(g1)} gaps of {len(t_dow)} scored assays",
            f"(b) FCC {a.skill_bases} classical bases x {int(tm.n_masks.iloc[0])} masks: skill (%) "
            f"{[round(x, 1) for x in tm.skill]}  at gap {f3(tm.gap_h)}  persistence {f3(tm.persistence)}",
            f"(b) skill (%) to 3 decimals: {[round(x, 3) for x in tm.skill]}; v1 inputs (bundle, 5 decimals) gave "
            f"{[round(x, 1) for x in tm_v1.skill]}, persistence {f3(tm_v1.persistence)}",
            f"(b) Dow HistGBDT thinned, k = {list(thin.index)}: skill (%) {[round(x, 1) for x in thin.skill]}  "
            f"at gap {[round(x, 2) for x in thin_gap]} h  scored {list(thin.n_eval)}",
            f"(c) FCC band: {f3(BAND)}  Dow band all valid {dow_band_all:.3f}, classical + hybrid {dow_band_cl:.3f}",
            f"(d) FCC mean alpha: {f3(t4.alpha)}  Dow mean alpha (valid bases): {dow_alpha:.3f}  grid max {grid_max}"]
    (out / "fig_feedback_density_v2.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info[1:]))


if __name__ == "__main__":
    main()
