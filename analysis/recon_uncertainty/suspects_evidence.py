#!/usr/bin/env python3
"""Evidence for the two suspect Dow validation assays (Figure fig:supp_suspects and the Supplementary Material, section "Uncertainty of the reconstructed assay schedule"):
published column and recovered events around each suspect, feasible apex range, static model prediction on
the hourly grid, and process-variable z-scores.  Writes the figure (fig_suspect_evidence.pdf, and a PNG)
and suspects_summary.csv, and prints the z-score lines that the text quotes.
usage: suspects_evidence.py [<outdir> [<intervals_raw.csv>]]
       (defaults: results/repro/recon_uncertainty/suspects_evidence, results/recon/intervals/intervals_raw.csv)
Reads the Dow files.  The figure, suspects_summary.csv and the printout hold Dow assay values and
predictions: keep them local.  public_tables.py takes only scale-free columns and the z-score lines.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))                         # package root
sys.path.insert(0, os.path.join(PKG, "recon"))                       # t4lib puts src/ on sys.path
import t4lib as L  # noqa: E402
from data_loaders import _add_dow_lags, DOW_META_COLS  # noqa: E402
import run_sparse_lab_dow as runner  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PKG, "results", "repro", "recon_uncertainty", "suspects_evidence")
INTERVALS = (sys.argv[2] if len(sys.argv) > 2
             else os.path.join(PKG, "results", "recon", "intervals", "intervals_raw.csv"))
os.makedirs(OUT, exist_ok=True)

raw = L.load_raw()
ets = {n: L.recover_with_pieces(raw[n]["t"], raw[n]["y"], raw[n]["float32"]) for n in ("train", "val")}
A = pd.read_csv(INTERVALS)
Av = A[(A.split == "val") & (A.kind_b == "vertex")].sort_values("t").reset_index(drop=True)

# canonical model matrices + hourly validation features for grid-wide predictions
trd, vad = L.frames_from_events(raw, ets["train"].df, ets["val"].df)
D = L.matrices_from_frames(trd, vad)
feature_cols = [c for c in trd.columns if c not in ["timestamp", L.TARGET] + DOW_META_COLS]
vg = vad.copy()
from data_loaders import _dow_hours  # noqa: E402
vg["_grid_time_h"] = _dow_hours(vg["timestamp"])
Xg, names = _add_dow_lags(vg, feature_cols, 5)
assert names == D["feat_names"]
okg = Xg.notna().all(axis=1).to_numpy()
Xg = Xg.to_numpy(dtype=float)

preds = {}
for base in ("HistGBDT", "PLS", "ExtraTrees", "Ridge"):
    m = runner.make_base(base, 42, D["kiv_indices"])
    with np.errstate(all="ignore"):
        m.fit(D["X_train"], D["y_train"])
        p = np.full(len(Xg), np.nan)
        p[okg] = np.asarray(m.predict(Xg[okg]), float)
    preds[base] = p

# z-scores of the 44 process variables relative to the training grid
tr_df = raw["train"]["df"]
Xtr = tr_df[feature_cols].to_numpy(float)
mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
Zv = (vad[feature_cols].to_numpy(float) - mu) / np.where(sd > 0, sd, np.nan)
Ztr = (Xtr - mu) / np.where(sd > 0, sd, np.nan)
maxz_tr = np.nanmax(np.abs(Ztr), 1)
maxz_v = np.nanmax(np.abs(Zv), 1)
tg = raw["val"]["t"]
yv = raw["val"]["y"]

train_max = float(np.nanmax(trd[L.TARGET]))
sus = Av[Av.value > train_max].copy()
rows = []
for e in sus.itertuples():
    i = int(np.clip(np.searchsorted(tg, e.t + 1e-6, side="right") - 1, 0, len(tg) - 1))
    k = int(np.flatnonzero(Av.t.to_numpy() == e.t)[0])
    prev, nxt = Av.iloc[k - 1], Av.iloc[k + 1]
    # where does the ramp into the suspect start? (previous event) and its slope
    slope_in = (e.value - prev.value) / (e.t - prev.t)
    win = (tg >= e.t - 24) & (tg <= e.t + 24) & np.isfinite(maxz_v)
    lag_ok = bool(okg[i])
    rows.append(dict(
        timestamp=str(e.timestamp), t_h=e.t, recovered_value=e.value, kind=e.kind,
        apex_time_lo=e.lo, apex_time_hi=e.hi, apex_value_lo=e.vmin, apex_value_hi=e.vmax,
        prev_event_t=prev.t, prev_event_value=prev.value, prev_gap_h=e.t - prev.t,
        next_event_t=nxt.t, next_event_value=nxt.value, next_gap_h=nxt.t - e.t,
        ramp_slope_in_per_h=slope_in,
        on_lab_grid=bool(abs(e.value - round(e.value, 2)) < 1e-3),
        next_on_lab_grid=bool(abs(nxt.value - round(nxt.value, 2)) < 1e-3),
        ratio_to_train_max=e.value / train_max,
        ratio_to_neighbours=e.value / np.mean([prev.value, nxt.value]),
        lag_features_complete=lag_ok,
        pred_HistGBDT=preds["HistGBDT"][i], pred_PLS=preds["PLS"][i], pred_ExtraTrees=preds["ExtraTrees"][i],
        pred_Ridge=preds["Ridge"][i],
        max_abs_z_at_suspect=float(maxz_v[i]),
        max_abs_z_window_pm24h=float(np.nanmax(maxz_v[win])),
        train_max_abs_z_p50=float(np.nanpercentile(maxz_tr, 50)),
        train_max_abs_z_p99=float(np.nanpercentile(maxz_tr, 99)),
        top_z_vars=", ".join(f"{feature_cols[j].split(':')[0]}={Zv[i, j]:+.1f}" for j in np.argsort(-np.abs(np.nan_to_num(Zv[i])))[:3]),
    ))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "suspects_summary.csv"), index=False)
print(S.T.to_string())

# frequency of one-hour "re-reads" in the recovered validation schedule
gv = np.diff(Av.t.to_numpy())
gv = gv[gv < 24]
print("validation gaps <=1.05 h: %d of %d (%.1f%%)" % ((gv <= 1.05).sum(), len(gv), 100 * np.mean(gv <= 1.05)))
print("validation gaps < 2 h: %d of %d (%.1f%%)" % ((gv < 2).sum(), len(gv), 100 * np.mean(gv < 2)))
# how often does a value > 2x its neighbours occur among recovered assays (train+val)?
for name in ("train", "val"):
    a = A[(A.split == name) & (A.kind_b == "vertex")].sort_values("t")
    v = a.value.to_numpy()
    r = v[1:-1] / np.maximum(0.5 * (v[:-2] + v[2:]), 1e-9)
    print(name, "assays > 2x mean of neighbours:", int(np.sum(r > 2)), "of", len(r), " max ratio %.2f" % np.max(r))

# ---------------------------------------------------------------- figure
# Drawn at the printed width of the supplement (\\textwidth = 452.97 pt) with figures/tools/cep_figstyle, so every
# font size below is the printed size (minimum 8 pt; checked by font_audit.py when saving).
sys.path.insert(0, os.path.join(PKG, "figures", "tools"))
import cep_figstyle as cs  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
cs.apply(width_frac=452.97 / cs.TEXTWIDTH_PT)
FS = 8.0
# x39 (feed column steam flow) sits ~+9 training SD above its training mean for most of the
# validation period, so it dominates max|z| everywhere; report max|z| over the other variables.
j39 = [j for j, c in enumerate(feature_cols) if c.startswith("x39")][0]
maxz_v_ex = np.nanmax(np.abs(np.delete(Zv, j39, 1)), 1)
fig = cs.figure(height_in=7.3)
gs = fig.add_gridspec(3, 2, height_ratios=[1.4, 1.0, 1.0], hspace=0.12, wspace=0.30,
                      left=0.1, right=0.98, bottom=0.15, top=0.85)
axes = np.empty((3, 2), dtype=object)
for c in range(2):
    for r in range(3):
        axes[r, c] = fig.add_subplot(gs[r, c], sharex=axes[0, c] if r else None)
kiv_show = ["x16:Primary Column Tails Temperature", "x22: Secondary Column Base Concentration",
            "x35: Secondary Column Tails Concentration", "Avg_Reactor_Outlet_Impurity"]
kiv_lab = ["x16 primary tails temperature", "x22 secondary base concentration",
           "x35 secondary tails concentration", "reactor-outlet impurity"]
kiv_col = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
C_SUS, C_EV = "#c0392b", "#1f5fa8"
for c, e in enumerate(S.itertuples()):
    w = (tg >= e.t_h - 36) & (tg <= e.t_h + 36)
    hrs = tg[w] - e.t_h
    ev = Av[(Av.t >= e.t_h - 36) & (Av.t <= e.t_h + 36)]
    normal = ev[ev.value <= train_max]
    ts = pd.Timestamp(e.timestamp)
    # row 1: published column, recovered assays, suspect apex range
    ax = axes[0, c]
    ax.plot(hrs, yv[w], color="0.6", lw=1.1)
    ax.plot(normal.t - e.t_h, normal.value, "o", ms=4, color=C_EV)
    ax.vlines(2.0, e.apex_value_lo, e.apex_value_hi, color=C_SUS, lw=4.5, alpha=0.6)
    ax.plot([0], [e.recovered_value], "X", ms=8, color=C_SUS)
    ax.axhline(train_max, color="k", lw=0.8, ls="--")
    ax.text(35, train_max * 1.12, f"largest training\nassay {train_max:.1f}", fontsize=FS, va="bottom", ha="right",
            linespacing=1.1)             # two short lines, clear of the steep drop at the suspect hour
    ax.set_yscale("log")
    ax.set_ylim(0.8, 70)
    ax.set_ylabel("impurity (log scale)")
    ax.set_title(f"({'ab'[c]}) {ts:%d %b %Y}, apex {ts:%H:%M}\u2013{ts + pd.Timedelta(hours=1):%H:%M}\n"
                 f"feasible value {e.apex_value_lo:.1f}\u2013{e.apex_value_hi:.1f}", loc="left", fontsize=9)
    # row 2: static predictions on the hourly grid
    ax = axes[1, c]
    ax.plot(hrs, preds["HistGBDT"][w], lw=1.1, color="#1f5fa8")
    ax.plot(hrs, preds["PLS"][w], lw=1.1, color="#e67e22")
    ax.plot(normal.t - e.t_h, normal.value, "o", ms=3.5, color="k")
    ax.set_ylabel("impurity")
    ax.set_ylim(0, 9)
    ax.plot([0], [8.65], "^", ms=5.5, color=C_SUS, clip_on=False)
    ax.text(1.5, 8.6, f"suspect {e.recovered_value:.1f} (off scale)", fontsize=FS, color=C_SUS, va="top")
    if not e.lag_features_complete:   # below the suspect label, clear of the curves and the assays
        ax.text(1.5, 7.5, "x37 missing at the\nsuspect hour: this\nassay is never scored", fontsize=FS,
                color="0.3", ha="left", va="top", linespacing=1.1)
    # row 3: z-scores of key inputs
    ax = axes[2, c]
    for col, lab, cc in zip(kiv_show, kiv_lab, kiv_col):
        jj = feature_cols.index(col)
        ax.plot(hrs, Zv[w, jj], lw=1.0, color=cc)
    ax.plot(hrs, maxz_v_ex[w], color="k", lw=0.9, ls=":")
    ax.axhline(3, color="0.6", lw=0.6, ls="--"); ax.axhline(-3, color="0.6", lw=0.6, ls="--")
    ax.set_ylabel("z-score vs training")
    ax.set_xlabel("hours from suspect assay")
    ax.set_ylim(-6, 8)
    ax.set_yticks([-5, 0, 5])
for ax in axes.ravel():
    ax.axvline(0, color=C_SUS, lw=0.6, alpha=0.6)
    ax.set_xlim(-36, 36)
for ax in axes[:2].ravel():
    ax.tick_params(labelbottom=False)
h1 = [Line2D([], [], color="0.6", lw=1.1), Line2D([], [], ls="", marker="o", ms=4, color=C_EV),
      Line2D([], [], ls="", marker="X", ms=8, color=C_SUS), Line2D([], [], color=C_SUS, lw=4, alpha=0.45),
      Line2D([], [], color="#1f5fa8", lw=1.1), Line2D([], [], color="#e67e22", lw=1.1)]
l1 = ["published hourly column", "recovered assays", "suspect (excluded)", "feasible apex value range",
      "static HistGBDT", "static PLS"]
h2 = [Line2D([], [], color=cc, lw=1.0) for cc in kiv_col] + [Line2D([], [], color="k", lw=0.9, ls=":")]
l2 = kiv_lab + ["max |z| over 43 inputs (x39 excluded)"]
leg1 = fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                  handlelength=1.8, columnspacing=1.6, borderaxespad=0.0)
leg2 = fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                  handlelength=1.8, columnspacing=1.6, borderaxespad=0.0)
for lg in (leg1, leg2):
    lg.set_in_layout(False)
fig.canvas.draw()
top_in = leg1.get_window_extent().height / fig.dpi + 0.08
bot_in = leg2.get_window_extent().height / fig.dpi + 0.10
# fit the grid between the two legend strips (cs.fit_gridspec reserves only a top strip)
for _ in range(8):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W_, H_ = fig.get_size_inches()
    dl, dr = 0.03 - bb.x0, bb.x1 - (W_ - 0.03)
    db, dt = (0.03 + bot_in) - bb.y0, bb.y1 - (H_ - 0.03 - top_in)
    if max(abs(dl), abs(dr), abs(db), abs(dt)) < 0.005:
        break
    gs.update(left=gs.left + dl / W_, right=gs.right - dr / W_, bottom=gs.bottom + db / H_, top=gs.top - dt / H_)
cs.save(fig, os.path.join(OUT, "fig_suspect_evidence.pdf"))
print("x39 z in validation: median %.2f, share > 3: %.2f" % (np.nanmedian(Zv[:, j39]), np.nanmean(Zv[:, j39] > 3)))
for e in S.itertuples():
    i = int(np.clip(np.searchsorted(tg, e.t_h + 1e-6, side="right") - 1, 0, len(tg) - 1))
    print(e.timestamp, "max|z| excl x39 = %.2f (validation percentile %.0f)" % (
        maxz_v_ex[i], 100 * np.nanmean(maxz_v_ex < maxz_v_ex[i])))
print("figure written")
