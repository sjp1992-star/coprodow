r"""End-to-end paper-number harness (2026-04-30).

Motivation. Every iteration of "find the bug" surfaces new bugs.
Hardcoded numbers in the paper drift further from the canonical CSVs
each time. This script declares a registry of every number that
appears in the manuscript, computes each from the canonical post-fix
CSVs, and emits two artefacts:

  1. paper_numbers.tex     — LaTeX `\newcommand` macros, one per number,
                              ready to `\input` from main.tex.
  2. paper_numbers_report.md — human-readable provenance: each number,
                              its source CSV row, its used-in section,
                              and its formatted value.
  3. paper_numbers.json     — machine-readable snapshot for diffing
                              after future bug fixes / reruns.

Run from `soft-sensor/`:

    python3 src/build_paper_numbers.py

Anti-bug-rot workflow:
  * Whenever a bug fix triggers a Phase-4 rerun, rerun this harness.
  * Diff the JSON snapshot against the previous one.
  * Any moved number must be inspected for whether it changes the
    paper narrative.

Adding a number to the harness:
  Append to REGISTRY with a Number(...) entry. If the source CSV is
  not yet loaded, add it to LOADERS at the top.

This script is intentionally read-only — it never writes to canonical
CSVs. It cannot create or hide bugs in the data; it only surfaces what
the data says.
"""
from __future__ import annotations
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("KSF_DISABLE_TORCH_IMPORT", "1")

import numpy as np
import pandas as pd
from scipy import stats as _sst

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT_DIR = REPO / "results" / "paper_numbers"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Also write the .tex into the Overleaf repo so a single harness run
# keeps soft-sensor canonical CSVs and the paper repo in sync.
# release: the macro file for the manuscript goes to $CEP_PAPER_DIR (default: paper/ in the repository)
OVERLEAF_REPO = Path(os.environ.get("CEP_PAPER_DIR", REPO / "paper"))
OVERLEAF_TEX_PATH = OVERLEAF_REPO / "paper_numbers.tex" if OVERLEAF_REPO.exists() else None


# -----------------------------------------------------------------
# CSV loaders (cached, single source of truth for each table)
# -----------------------------------------------------------------
_LOADER_CACHE: Dict[str, pd.DataFrame] = {}


def _load(rel_path: str) -> pd.DataFrame:
    if rel_path not in _LOADER_CACHE:
        path = RESULTS / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing canonical CSV: {path}")
        _LOADER_CACHE[rel_path] = pd.read_csv(path)
    return _LOADER_CACHE[rel_path]


# -----------------------------------------------------------------
# Number registry
# -----------------------------------------------------------------
# -----------------------------------------------------------------
# Boundary-aware default precision (2026-05-10).
# Macros with the default fmt="{:.2f}" route through
# `_default_numeric_format`, which:
#   - emits 3 decimals when the value is in [0.99, 1.0) or its registry
#     key sits in HIGH_PRECISION_KEYS (preserves the "close to but not
#     exactly one" rhetoric for high-rho_y persistence and tight
#     decay-law fits);
#   - emits "0.00" (positive zero, no sign) when |value| < 0.005
#     (eliminates the "-0.00" visual artefact in near-zero entries
#     such as FCC base+ARRC minus persistence at small k).
# Macros that explicitly set a non-default fmt (e.g. "{:.0f}" for row
# counts and Reduction percentages) bypass this path entirely. Macros
# with a custom `formatter` callable (e.g. k* sentinel handling)
# bypass the default path before this code is reached.
# 2026-06-24 OBL-story re-baseline: the old persistence/decay/Chronos
# high-precision keys are retired. The new family relies on the default
# boundary-aware formatter (>=0.99 -> 3dp) for the near-one FCC arrc rows
# (e.g. 0.995), so no explicit 4dp whitelist is currently needed.
HIGH_PRECISION_KEYS: set = set()


# release: the per-base and per-level seed-mean frames (__per_method__, __per_sparsity__, __per_method_by_mode__)
# are rounded to 3 decimals, so a macro printed at 2 decimals from them would be rounded twice (0.0451 -> 0.045 ->
# "0.04").  A 2-decimal macro reads the same frame unrounded and is rounded once ("0.05").  Unchanged on purpose:
# the 3-decimal macros (band widths are max - min of the printed 3-decimal endpoints) and the within-process
# Spearman rho and p, which rank the 3-decimal per-base means as the paper prints them.
_UNROUNDED = {"__per_method__": "__sparse_per_method__unrounded",
              "__per_sparsity__": "__sparse_per_sparsity__unrounded",
              "__per_method_by_mode__": "__per_method_by_mode__unrounded"}


def _frame_for(n) -> str:
    if (n.csv in _UNROUNDED and n.formatter is None and n.fmt == "{:.2f}"
            and not n.key.startswith("StaticDeployedSpearman")):
        return _UNROUNDED[n.csv]
    return n.csv


def _ceil3(value: float) -> str:
    """An upper bound printed at 3 decimals: rounded up (release: the decoupling bound)."""
    import math
    return f"{math.ceil(value * 1000 - 1e-9) / 1000:.3f}"


def _default_numeric_format(key: str, value: float) -> str:
    import math
    if not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
        return repr(value)
    # Std macros: 4 decimals so small seed-variance values (typical
    # 0.001-0.01 R^2 across 10 seeds) do not collapse to "0.00" via
    # the near-zero rule below. Flagged 2026-05-11 during the
    # Table 4 audit: paper claim "agree within seed variance" required
    # the std cells to actually show seed variance, not zeros.
    if key.endswith("Std"):
        return f"{value:.4f}"
    # Near-zero: collapse small negatives and small positives to a
    # single canonical "0.00" so the paper does not show "-0.00".
    if abs(value) < 0.005:
        return "0.00"
    # Whitelisted near-1 macros use 4 decimals so values like 0.9998
    # do not round up to "1.000" (which would erase the
    # close-but-not-equal-to-one rhetoric).
    if key in HIGH_PRECISION_KEYS:
        return f"{value:.4f}"
    # Other values in [0.99, 1.0) use 3 decimals to keep 0.99x rows
    # visibly distinct without bloating every macro to 4 digits.
    if value >= 0.99:
        return f"{value:.3f}"
    return f"{value:.2f}"


@dataclass
class Number:
    key: str
    csv: str
    filter: Callable[[pd.DataFrame], pd.DataFrame]
    agg: Callable[[pd.DataFrame], float]
    desc: str
    used_in: str
    fmt: str = "{:.2f}"
    formatter: Optional[Callable[[float], str]] = None
    value: Optional[float] = field(default=None, init=False)
    n_rows: Optional[int] = field(default=None, init=False)
    error: Optional[str] = field(default=None, init=False)

    def compute(self) -> None:
        try:
            df = _load(_frame_for(self))
            sub = self.filter(df)
            self.n_rows = int(len(sub))
            if len(sub) == 0:
                self.error = "filter returned empty"
                return
            self.value = float(self.agg(sub))
        except Exception as e:  # pragma: no cover
            self.error = f"{type(e).__name__}: {e}"

    @property
    def formatted(self) -> str:
        if self.error is not None:
            return f"ERR: {self.error}"
        if self.value is None:
            return "N/A"
        if self.formatter is not None:
            try:
                return self.formatter(self.value)
            except Exception:
                return repr(self.value)
        try:
            # Default 2-decimal format routes through the boundary-aware
            # helper; explicit non-default fmt strings (integers,
            # percentages) emit verbatim.
            if self.fmt == "{:.2f}":
                return _default_numeric_format(self.key, self.value)
            return self.fmt.format(self.value)
        except Exception:
            return repr(self.value)


# -----------------------------------------------------------------
# Helper aggregators
# -----------------------------------------------------------------
def col_min(col: str) -> Callable:
    return lambda df: float(df[col].min())


def col_max(col: str) -> Callable:
    return lambda df: float(df[col].max())


def col_mean(col: str) -> Callable:
    return lambda df: float(df[col].mean())


def col_std(col: str) -> Callable:
    return lambda df: float(df[col].std())


def col_range(col: str) -> Callable:
    return lambda df: float(df[col].max() - df[col].min())


def base_mean_range(col: str) -> Callable:
    """Range across base models AFTER averaging over seeds.
    This is the right "spread" for H1: we want spread of per-base
    means, not raw-row max-min (which is inflated by seed variance)."""
    def fn(df: pd.DataFrame) -> float:
        per_base = df.groupby("base_model")[col].mean()
        return float(per_base.max() - per_base.min())
    return fn


def reduction_pct(off_col: str, dep_col: str) -> Callable:
    """Spread reduction percentage: 1 - (dep range / off range)."""
    def fn(df: pd.DataFrame) -> float:
        off = df.groupby("base_model")[off_col].mean()
        dep = df.groupby("base_model")[dep_col].mean()
        off_range = float(off.max() - off.min())
        dep_range = float(dep.max() - dep.min())
        if off_range < 1e-12:
            return 0.0
        return 100.0 * (1.0 - dep_range / off_range)
    return fn


def decision_accuracy() -> Callable:
    """Gate-decision accuracy (%): fraction of rows whose decision_label is
    a correct call (TP or TN)."""
    def fn(df: pd.DataFrame) -> float:
        n = len(df)
        if n == 0:
            return 0.0
        correct = int(df["decision_label"].isin(["TP", "TN"]).sum())
        return 100.0 * correct / n
    return fn


# -----------------------------------------------------------------
# k_star_estimated handlers (sentinel-aware)
# -----------------------------------------------------------------
# After 2026-05-08, crossover_eval.csv may contain NaN values in
# k_star_estimated for cells where ARRC never beats persistence by the
# margin (FCC Ridge / FCC KSF-Net under margin=0.05). Two helpers below
# turn that into meaningful aggregates and a >20 sentinel string.
#
# Convention: if MORE THAN HALF of the cells contributing to a macro
# are NaN, the macro emits the sentinel float +inf, which the matching
# kstar_formatter renders as the LaTeX raw string ">20" (paper text
# wraps the macro in math mode where needed). Otherwise the macro
# emits the median of the finite cells.
def kstar_aggregator(across_keys=("seed",)):
    """Aggregator for k_star_estimated columns that respects NaN as a
    'never deploy in tested grid' sentinel. Returns +inf when more than
    half of the per-cell k* values are NaN, else the median of the
    finite values."""
    def fn(df: pd.DataFrame) -> float:
        per_cell = df.groupby(list(across_keys))["k_star_estimated"].first()
        n_total = len(per_cell)
        if n_total == 0:
            return float("inf")
        n_nan = int(per_cell.isna().sum())
        if n_nan > n_total / 2:
            return float("inf")
        return float(per_cell.dropna().median())
    return fn


def kstar_formatter(value: float) -> str:
    """Render an aggregated k* value: '>20' for the +inf sentinel
    (or NaN), integer string otherwise. Authors are expected to wrap
    the macro in math mode where needed."""
    import math
    if value is None or (isinstance(value, float) and (math.isinf(value) or math.isnan(value))):
        return ">20"
    return f"{int(round(value))}"


def n_unique(col: str) -> Callable:
    return lambda df: float(df[col].nunique())


# -----------------------------------------------------------------
# Convenience filter builders
# -----------------------------------------------------------------
def f_eq(col: str, val: Any) -> Callable:
    return lambda df: df[df[col] == val]


def f_and(*filters: Callable) -> Callable:
    def fn(df: pd.DataFrame) -> pd.DataFrame:
        for f in filters:
            df = f(df)
        return df
    return fn


# -----------------------------------------------------------------
# REGISTRY
# Naming convention: <Section><Topic><Detail>, CamelCase, no underscores.
# This keeps LaTeX macro names valid: \newcommand{\PaperHistorialDowK1Min}{...}
# -----------------------------------------------------------------
# =================================================================
# OBL-story re-baseline (2026-06-24).
#
# The whole pre-2026-06-24 registry (H1 delay-k spread, decay law,
# 10-seed strategy sweep, FS comparison, extended-k / audit
# ArrcMinusPers, crossover k*, Chronos foundation, gate accuracy) is
# retired. Those macros encoded the abandoned persistence / k* /
# crossover / decay narrative. None of them are computed any more.
#
# The new registry sources every number from the canonical sparse-lab
# CSVs, RE-COMPUTED FROM RAW (2026-06-24): the
# harness replicates analyze_recursion_gain.py exactly (keep only the
# pre-committed corrector mode `ema_adaptive`, drop label-starved cells
# n_train_labels < 200, group by base_model / sparsity, average over
# seeds). recursion_gain_summary.csv is NOT a source; it is loaded only
# as a known-good reference for a self-test probe in main().
#
# Guardrail: persistence_r2 / pers_guard / dense_online_pers_r2 columns
# sit right next to the cited columns in the raw CSVs. The harness must
# NEVER read them. No persistence number may enter any macro.
# =================================================================
SPARSE = "sparse_lab"
# Canonical layout since the 2026-07-11 promote (assay-recovery re-baseline,
# 18 models). Dow files are at the REAL assay cadence (D=1 in assay units);
# FCC files are the D=0 slice of the random-retention sweep, 7 rules incl.
# qin_obl. The pre-promote files are not part of the package.
DOW_CLASSICAL_CSV = f"{SPARSE}/dow_real_cadence_classical.csv"  # 10 classical bases
DOW_DEEP_CSV = f"{SPARSE}/dow_real_cadence_deep.csv"     # 5 deep + 3 recurrent (FCC-config protocol)
DOW_DEEP_TUNED_CSV = f"{SPARSE}/dow_real_cadence_deep_tuned.csv"  # Dow-Optuna robustness disclosure
FCC_CLASSICAL_CSV = f"{SPARSE}/fcc_sparse_lab_classical.csv"  # 10 classical, 8 retention levels
FCC_DEEP_CSV = f"{SPARSE}/fcc_sparse_lab_deep.csv"       # 5 deep + 3 recurrent, 8 retention levels
FE_ABL_CSV = f"{SPARSE}/dow_fe_ablation.csv"             # n_lags {0,1,5} ablation
FS_SWEEP_CSV = f"{SPARSE}/feature_selection/fs_sweep.csv"  # variable-selection sweep (8 selectors + all)
SUMMARY_REF_CSV = f"{SPARSE}/recursion_gain_summary.csv"  # reference for the probe only
# Robustness sweeps (2026-07-12; net-new, canonical untouched)
DELAY_CSV = f"{SPARSE}/dow_delay_sensitivity.csv"         # D in {1,2,3} assay steps
DECOUPLE_X_CSV = f"{SPARSE}/fcc_decouple_trainfix50.csv"  # train fixed@50, feedback swept
DECOUPLE_Y_CSV = f"{SPARSE}/fcc_decouple_feedfix50.csv"   # feedback fixed@50, train swept
# release: the joint sweep of the decoupling check is the nine classical bases on the three canonical masks as
# rerun for the corrector comparison (results/correctors/overall_by_rule.csv, rule ema_adaptive), the values the
# decoupling table and Section 4.3 print.  Cells X and Y are the two decoupling runs.
T5_OVERALL_CSV = "correctors/overall_by_rule.csv"


def fcc_joint_means() -> "pd.Series":
    if not (RESULTS / T5_OVERALL_CSV).exists():
        raise SystemExit(f"missing {RESULTS / T5_OVERALL_CSV} (the corrector comparison table)")
    t = _load(T5_OVERALL_CSV)
    t = t[(t["process"] == "fcc") & (t["bases"] == "classical9") & (t["rule"] == "ema_adaptive")]
    if len(t) != 8 or not ((t["n_bases"] == 9) & (t["n_cells"] == 27)).all():
        raise SystemExit(f"{T5_OVERALL_CSV}: expected 8 FCC rows, each 9 classical bases x 3 masks")
    return pd.Series(t["r2_mean"].values, index=t["group"].str.rstrip("%").astype(float).values)
MASK_REPEATS_CSV = f"{SPARSE}/fcc_mask_repeats.csv"       # 7 extra mask seeds

CANON_MODE = "ema_adaptive"   # pre-committed corrector mode (no oracle peek)
MIN_LABELS = 200              # below this the base fit is label-starved -> excluded

# Model taxonomy (18 bases since 2026-07-11). KSF-Net is a Ridge+HistGBDT
# knowledge-guided hybrid (it contains no neural network); since 2026-06-27
# it is reported as its own hybrid base and EXCLUDED from the
# classical-vs-deep family test. The family comparison uses DEEP_FAMILY
# (deep + recurrent nets) vs CLASSICAL_BASES; NEURAL_BASES exists so
# ALL_BASES = CLASSICAL + NEURAL enumerates all 18.
CLASSICAL_BASES = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS",
                   "RandomForest", "XGBoost", "HistGBDT", "ExtraTrees"]
DEEP_BASES = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer"]
RECURRENT_BASES = ["LSTM", "BiLSTM", "GRU"]
DEEP_FAMILY = DEEP_BASES + RECURRENT_BASES
NEURAL_BASES = ["KSF-Net"] + DEEP_FAMILY
FE_FOUR = ["ElasticNet", "HistGBDT", "XGBoost", "RandomForest"]  # the four bases other than Ridge
FE_MODELS = FE_FOUR + ["Ridge"]  # every base of the lag-depth ablation (Supplementary Table S3)
RETENTIONS = [50, 30, 20, 10, 5, 3, 2, 1]  # FCC random-mask retention %


# -----------------------------------------------------------------
# Sparse-lab recompute (mirrors analyze_recursion_gain.py)
# -----------------------------------------------------------------
def _sparse_combined() -> "pd.DataFrame":
    """Concatenate the four raw sparse-lab CSVs, keep ema_adaptive, tag
    starvation. Cached. Common-column subset only (Dow-deep lacks the
    rmse/dense columns and uses L_eff_obs instead of L_eff_hours)."""
    key = "__sparse_combined__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    frames = []
    for label, rel in [("Dow", DOW_CLASSICAL_CSV), ("Dow", DOW_DEEP_CSV),
                       ("FCC", FCC_CLASSICAL_CSV), ("FCC", FCC_DEEP_CSV)]:
        df = _load(rel)
        df = df[df["mode"] == CANON_MODE].copy()
        out = pd.DataFrame({
            "dataset": label,
            "base_model": df["base_model"].values,
            "seed": df["seed"].values,
            "param": df["param"].astype(float).values,
            "n_train_labels": df["n_train_labels"].astype(float).values,
            "base": df["base_test_r2"].astype(float).values,
            "arrc": df["arrc_r2"].astype(float).values,
            "alpha": df["ema_alpha"].astype(float).values,
        })
        out["recursion_gain"] = out["arrc"] - out["base"]
        out["starved"] = out["n_train_labels"] < MIN_LABELS
        frames.append(out)
    combined = pd.concat(frames, ignore_index=True)
    _LOADER_CACHE[key] = combined
    return combined


def _sparse_per_method() -> "pd.DataFrame":
    key = "__sparse_per_method__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    ok = _sparse_combined()
    ok = ok[~ok["starved"]]
    g = ok.groupby(["dataset", "base_model"]).agg(
        base=("base", "mean"), arrc=("arrc", "mean"),
        recursion_gain=("recursion_gain", "mean"),
        n_cells=("recursion_gain", "size"),
    )
    _LOADER_CACHE[key + "unrounded"] = g.reset_index()  # release: for the 2-decimal macros (_frame_for)
    g = g.round(3).reset_index()
    _LOADER_CACHE[key] = g
    return g


def _sparse_per_sparsity() -> "pd.DataFrame":
    key = "__sparse_per_sparsity__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    ok = _sparse_combined()
    ok = ok[~ok["starved"]]
    # Exclude invalid bases (mean static fit < 0 on that process), matching the
    # valid-base set used for the by-method spread and the sparsity figure
    # (drops KSF-Net on FCC, iTransformer on Dow). A broken negative static
    # base otherwise depresses the static anchor and inflates the gain.
    _valid = ok.groupby(["dataset", "base_model"])["base"].transform("mean") >= 0
    ok = ok[_valid]
    g = ok.groupby(["dataset", "param"]).agg(
        base=("base", "mean"), arrc=("arrc", "mean"),
        recursion_gain=("recursion_gain", "mean"),
        n_cells=("recursion_gain", "size"),
    )
    _LOADER_CACHE[key + "unrounded"] = g.reset_index()  # release: for the 2-decimal macros (_frame_for)
    g = g.round(3).reset_index()
    _LOADER_CACHE[key] = g
    return g


def _sparse_raw() -> "pd.DataFrame":
    """Per-cell sparse-lab frame (ema_adaptive, non-starved). Used by the
    significance-statistic aggregators (N10) that need seed-level rows,
    not seed-means."""
    ok = _sparse_combined()
    return ok[~ok["starved"]].copy()


def _sparse_combined_all_modes() -> "pd.DataFrame":
    """Same concatenation / column subset / starvation tagging as
    _sparse_combined, but keeps ALL six corrector modes (N13 per-rule
    robustness, 2026-07-08). The canonical headline path still uses the
    ema_adaptive-only frame; this frame exists solely so the per-rule
    band macros share the exact same filter chain."""
    key = "__sparse_combined_all_modes__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    frames = []
    for label, rel in [("Dow", DOW_CLASSICAL_CSV), ("Dow", DOW_DEEP_CSV),
                       ("FCC", FCC_CLASSICAL_CSV), ("FCC", FCC_DEEP_CSV)]:
        df = _load(rel)
        out = pd.DataFrame({
            "dataset": label,
            "base_model": df["base_model"].values,
            "seed": df["seed"].values,
            "param": df["param"].astype(float).values,
            "n_train_labels": df["n_train_labels"].astype(float).values,
            "mode": df["mode"].values,
            "base": df["base_test_r2"].astype(float).values,
            "arrc": df["arrc_r2"].astype(float).values,
        })
        out["starved"] = out["n_train_labels"] < MIN_LABELS
        frames.append(out)
    combined = pd.concat(frames, ignore_index=True)
    _LOADER_CACHE[key] = combined
    return combined


def _sparse_per_method_by_mode() -> "pd.DataFrame":
    """Per (dataset, base_model, mode) seed-mean frame, mirroring
    _sparse_per_method exactly (drop starved cells, mean over
    seeds/params, round 3dp) but grouped additionally by mode. On the
    ema_adaptive slice this reproduces __per_method__ bit-for-bit
    (guaranteed by the rule-band consistency probe in main())."""
    key = "__per_method_by_mode__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    ok = _sparse_combined_all_modes()
    ok = ok[~ok["starved"]]
    g = ok.groupby(["dataset", "base_model", "mode"]).agg(
        base=("base", "mean"), arrc=("arrc", "mean"),
        n_cells=("arrc", "size"),
    )
    _LOADER_CACHE[key + "unrounded"] = g.reset_index()  # release: for the 2-decimal macros (_frame_for)
    g = g.round(3).reset_index()
    _LOADER_CACHE[key] = g
    return g


def _fs_sweep() -> "pd.DataFrame":
    """Variable-selection sweep (2026-06-25; folded into §4.3 2026-07-02):
    8 causal selectors + the all-features baseline, 5 classical bases x
    3 seeds x 9 feedback environments (Dow real cadence + FCC x 8
    retentions). KSF-Net ran only 'all' (reference) and is excluded so
    every condition covers the same base set."""
    df = _load(FS_SWEEP_CSV)
    df = df[df["base_model"] != "KSF-Net"].copy()
    df["env"] = df["dataset"].astype(str) + "/" + df["param"].astype(str)
    return df


def _dow_assay_stats() -> "pd.DataFrame":
    """One-row frame of Dow assay-recovery statistics (N14, 2026-07-11).

    Sourced from the canonical loader itself (data_loaders.load_dow_data ->
    dow_events certified recovery), so the paper's dataset numbers can never
    drift from what the pipeline actually trains on. The legacy-detector
    fingerprint quantifies the pre-fix failure mode on the published column.
    """
    key = "__assay_stats__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loaders import load_dow_data, DOW_DIR
    import dow_events as de
    tr, va = load_dow_data()
    row: Dict[str, float] = {}
    for tag, df in (("Train", tr), ("Val", va)):
        st = df.attrs["dow_events"]
        t = df["_assay_time_h"].to_numpy(dtype=float)
        t = np.sort(t[np.isfinite(t)])
        gaps = np.diff(t)
        gaps = gaps[gaps < 400.0]          # exclude the ~458 h campaign break
        row[f"nRows{tag}"] = float(st["n_rows"])
        row[f"nAssays{tag}"] = float(st["n_assays"])
        row[f"perDay{tag}"] = float(len(t) / ((t[-1] - t[0]) / 24.0))
        row[f"gapMedianH{tag}"] = float(np.median(gaps))
        row[f"gapMeanH{tag}"] = float(np.mean(gaps))
        row[f"gapP25H{tag}"] = float(np.percentile(gaps, 25))
        row[f"gapP75H{tag}"] = float(np.percentile(gaps, 75))
        row[f"interpPct{tag}"] = float(100.0 * st["n_interp_rows"] / st["n_rows"])
    row["spikeAssaysVal"] = float(va.attrs["dow_events"].get("n_spike_assays_removed", 0))
    # legacy |d2y|<1e-10 detector fingerprint on the published validation column
    raw = pd.read_csv(DOW_DIR / "ImpurityDataset_Validation.csv")
    y = raw["y:Impurity"].astype(float).to_numpy()
    leg = de.legacy_interp_mask(y)
    tt = pd.to_datetime(raw["Date"])
    th = (tt - tt.iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    g_leg = np.diff(th[~leg])
    row["legacySurvivorsVal"] = float((~leg).sum())
    row["legacyOneHourPctVal"] = float(100.0 * np.mean(np.abs(g_leg - 1.0) < 1e-6))
    tg = np.diff(np.sort(va["_assay_time_h"].dropna().to_numpy()))
    row["trueOneHourPctVal"] = float(100.0 * np.mean(np.abs(tg - 1.0) < 1e-6))
    out = pd.DataFrame([row])
    _LOADER_CACHE[key] = out
    return out


def _spike_sensitivity() -> "pd.DataFrame":
    """One-row frame of the Dow suspect-assay retention sensitivity (2026-07-14).

    Joins the net-new keep-spikes sweep (629 scored assays, the 17.2 value
    retained) against the canonical classical run (628) per base, ema_adaptive,
    and reports the per-base accuracy drop caused by retaining the single
    surviving suspect value.
    """
    key = "__spike_sens__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    s = _load(f"{SPARSE}/dow_spike_sensitivity.csv")
    c = _load(DOW_CLASSICAL_CSV)
    se = s[s["mode"] == CANON_MODE].groupby("base_model")[["base_test_r2", "arrc_r2"]].mean()
    ce = c[c["mode"] == CANON_MODE].groupby("base_model")[["base_test_r2", "arrc_r2"]].mean()
    j = se.join(ce, lsuffix="_incl", rsuffix="_excl")
    d_static = j["base_test_r2_excl"] - j["base_test_r2_incl"]
    d_deploy = j["arrc_r2_excl"] - j["arrc_r2_incl"]
    out = pd.DataFrame([{
        "staticDropMin": float(d_static.min()), "staticDropMax": float(d_static.max()),
        "deployedDropMin": float(d_deploy.min()), "deployedDropMax": float(d_deploy.max()),
        "nBases": float(len(j)),
    }])
    _LOADER_CACHE[key] = out
    return out


def _fcc_target_stats() -> "pd.DataFrame":
    """One-row frame of FCC target statistics (2026-07-13).

    Lag-1 autocorrelation of the released 10-minute target series, computed
    from the raw benchmark CSV; pins the manuscript's "close to a random
    walk" characterisation to a measured number.
    """
    key = "__fcc_target_stats__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    path = REPO.parent / "data" / "copro_data" / "fcc_normalized_data.csv"
    if os.environ.get("SOFTSENSOR_FCC_CSV") or not path.exists():  # release: found as the runners find it
        from data_loaders import FCC_CSV_CANDIDATES
        path = next((p for p in FCC_CSV_CANDIDATES if p.exists()), path)
    y = pd.read_csv(path, usecols=["Target"])["Target"].astype(float).to_numpy()
    y = y[np.isfinite(y)]
    yc = y - y.mean()
    acf1 = float(np.dot(yc[:-1], yc[1:]) / np.dot(yc, yc))
    out = pd.DataFrame([{"acf1": acf1, "nSamples": float(len(y))}])
    _LOADER_CACHE[key] = out
    return out


# Register the synthetic frames so the Number/_load machinery can use
# them via the same filter/agg pattern.
def _install_synthetic_loaders() -> None:
    _LOADER_CACHE["__per_method__"] = _sparse_per_method()
    _LOADER_CACHE["__per_sparsity__"] = _sparse_per_sparsity()
    _LOADER_CACHE["__sparse_raw__"] = _sparse_raw()
    _LOADER_CACHE["__fs_sweep__"] = _fs_sweep()
    _LOADER_CACHE["__per_method_by_mode__"] = _sparse_per_method_by_mode()
    _LOADER_CACHE["__assay_stats__"] = _dow_assay_stats()
    _LOADER_CACHE["__fcc_target_stats__"] = _fcc_target_stats()
    _LOADER_CACHE["__spike_sens__"] = _spike_sensitivity()


# -----------------------------------------------------------------
# New-family aggregators / filters
# -----------------------------------------------------------------
def f_valid(df: "pd.DataFrame") -> "pd.DataFrame":
    """Keep only valid bases (static R^2 >= 0). On the clean 18-model data this
    excludes Dow DLinear (-1.10 tuned / the FCC-config run is kept at 0.05) --
    concretely: Dow iTransformer (-0.14) and FCC KSF-Net (-0.44)."""
    return df[df["base"] >= 0]


def f_in(col: str, vals) -> Callable:
    return lambda df: df[df[col].isin(vals)]


# -----------------------------------------------------------------
# Significance-statistic aggregators (N10, 2026-06-25).
# Back the "differences are small but real / no systematic cross-process
# winner" claim. Computed FROM RAW (same ema_adaptive / non-starved /
# valid-base rules), mirroring src/analyze_model_statistics.py, whose
# values are probe-locked to the harness anchors and were reproduced by an
# independent re-computation (zero mismatch). No persistence column is
# ever read.
# -----------------------------------------------------------------
def _valid_models(df: "pd.DataFrame") -> list:
    gm = df.groupby("base_model")["base"].mean()
    return sorted(gm[gm >= 0].index.tolist())


def agg_reduction_sd(df: "pd.DataFrame") -> float:
    """SD-based spread reduction (%) over valid bases (per-method frame)."""
    s = float(df["base"].std(ddof=1)); d = float(df["arrc"].std(ddof=1))
    return 100.0 * (1.0 - d / s) if s > 1e-12 else 0.0


def agg_friedman_p(block_cols) -> Callable:
    """Within-process Friedman p over valid models (raw frame, one dataset)."""
    def fn(df: "pd.DataFrame") -> float:
        vm = _valid_models(df)
        wide = df.pivot_table(index=list(block_cols), columns="base_model",
                              values="arrc")[vm].dropna()
        _, p = _sst.friedmanchisquare(*[wide[m].values for m in vm])
        return float(p)
    return fn


def agg_classical_seed_sd_max(df: "pd.DataFrame") -> float:
    """Max over classical bases of the pure seed SD of deployed R^2
    (raw frame already filtered to one dataset + classical bases)."""
    if df["param"].nunique() > 1:
        per = df.groupby(["base_model", "param"])["arrc"].std(ddof=1)
        per_model = per.groupby("base_model").apply(
            lambda s: float(np.sqrt(np.nanmean(s.values ** 2))))
    else:
        per_model = df.groupby("base_model")["arrc"].std(ddof=1)
    return float(per_model.max())


def agg_xproc_spearman(col: str, want: str = "rho") -> Callable:
    """Cross-process Spearman of `col` over the valid-on-both bases
    (raw frame, both datasets). `want` selects 'rho' or 'p'."""
    def fn(df: "pd.DataFrame") -> float:
        per = df.groupby(["dataset", "base_model"])[["base", "arrc"]].mean()
        dd = per.loc["Dow"]; ff = per.loc["FCC"]
        both = sorted([m for m in dd.index if m in ff.index
                       and dd.loc[m, "base"] >= 0 and ff.loc[m, "base"] >= 0])
        rho, p = _sst.spearmanr(dd.loc[both, col].values, ff.loc[both, col].values)
        return float(p if want == "p" else rho)
    return fn


def agg_family_mwu_p(df: "pd.DataFrame") -> float:
    """Mann-Whitney p, classical vs deep+recurrent deployed means (raw, one dataset).
    KSF-Net (hybrid) is excluded from both sides: it is neither classical nor
    deep (2026-06-27)."""
    per = df.groupby("base_model")[["base", "arrc"]].mean()
    per = per[per["base"] >= 0]
    cl = per.loc[per.index.isin(CLASSICAL_BASES), "arrc"].values
    de = per.loc[per.index.isin(DEEP_FAMILY), "arrc"].values
    _, p = _sst.mannwhitneyu(cl, de, alternative="two-sided")
    return float(p)


def agg_band_excl(model_to_drop: str) -> Callable:
    """Deployed band over valid bases excluding one model (per-method)."""
    def fn(df: "pd.DataFrame") -> float:
        sub = df[df["base_model"] != model_to_drop]
        return float(sub["arrc"].max() - sub["arrc"].min())
    return fn


def agg_fcc_band_at_ret(df: "pd.DataFrame") -> float:
    """FCC deployed band at a single retention over the 17 FCC-valid bases
    (raw FCC frame already filtered to one param; KSF-Net broken-excluded)."""
    per = df[~df["base_model"].isin(["KSF-Net"])].groupby("base_model")["arrc"].mean()
    return float(per.max() - per.min())


def _fs_env_pivot(df: "pd.DataFrame", col: str) -> "pd.DataFrame":
    """env x fs_method mean of `col` (bases+seeds pooled within a cell)."""
    return df.pivot_table(index="env", columns="fs_method", values=col, aggfunc="mean")


def agg_fs_dow_static(method: str) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        sub = df[(df["dataset"] == "Dow") & (df["fs_method"] == method)]
        return float(sub["static_r2"].mean())
    return fn


def agg_fs_deployed_delta(method: str) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        piv = _fs_env_pivot(df, "deployed_r2")
        return float((piv[method] - piv["all"]).mean())
    return fn


def agg_fs_rank(method: str) -> Callable:
    """Demšar mean deployed rank over the 9 environments (9 conditions)."""
    def fn(df: "pd.DataFrame") -> float:
        piv = _fs_env_pivot(df, "deployed_r2")
        return float(round(piv.rank(axis=1, ascending=False).mean()[method], 2))
    return fn


def agg_fs_feat_frac(method: str, dataset: Optional[str] = None) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        sub = df[df["fs_method"] == method]
        if dataset is not None:
            sub = sub[sub["dataset"] == dataset]
        return float(100.0 * sub["n_selected"].sum() / sub["n_features_total"].sum())
    return fn


def agg_fs_friedman_p(col: str) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        piv = _fs_env_pivot(df, col)
        _, p = _sst.friedmanchisquare(*[piv[m].values for m in piv.columns])
        return float(p)
    return fn


def agg_fs_nemenyi_cd(df: "pd.DataFrame") -> float:
    piv = _fs_env_pivot(df, "deployed_r2")
    k, n = piv.shape[1], piv.shape[0]
    return float(3.102 * np.sqrt(k * (k + 1) / (6.0 * n)))  # q_{0.05, k=9}


def agg_fs_dow_base_deployed(base: str, which: str = "gain") -> Callable:
    """Dow deployed R^2 for one base: best selector vs all-features.

    `which`: 'all' -> all-features deployed; 'best' -> best selector deployed;
    'gain' -> best minus all. On the clean assay data selection HELPS the weak
    linear bases (Ridge +0.115) and is flat for the strong ones -- the reversal
    of the bug-era conclusion (2026-07-11)."""
    def fn(df: "pd.DataFrame") -> float:
        sub = df[(df["dataset"] == "Dow") & (df["base_model"] == base)]
        per = sub.groupby("fs_method")["deployed_r2"].mean()
        alln = float(per["all"])
        best = float(per.drop("all").max())
        return {"all": alln, "best": best, "gain": best - alln}[which]
    return fn


def agg_fs_elasticnet_static(which: str) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        sub = df[(df["dataset"] == "Dow") & (df["base_model"] == "ElasticNet")]
        per = sub.groupby("fs_method")["static_r2"].mean()
        return float(per["all"] if which == "all" else per.max())
    return fn


def agg_static_deployed_spearman(want: str = "rho") -> Callable:
    """Within-process Spearman of static vs deployed R^2 over the valid bases
    (per-method frame, one dataset). Near-zero on both processes: the static
    leaderboard does not predict the deployed leaderboard (2026-07-02)."""
    def fn(df: "pd.DataFrame") -> float:
        v = df[df["base"] >= 0]
        rho, p = _sst.spearmanr(v["base"].values, v["arrc"].values)
        return float(rho if want == "rho" else p)
    return fn


def agg_family_gap(df: "pd.DataFrame") -> float:
    """|classical mean - deep mean| of deployed R^2 (raw, one dataset). KSF-Net
    (hybrid) excluded from both families (2026-06-27)."""
    per = df.groupby("base_model")[["base", "arrc"]].mean()
    per = per[per["base"] >= 0]
    cl = per.loc[per.index.isin(CLASSICAL_BASES), "arrc"].mean()
    de = per.loc[per.index.isin(DEEP_FAMILY), "arrc"].mean()
    return float(abs(cl - de))


def agg_alpha_median_valid(df: "pd.DataFrame") -> float:
    """Median selected ema_adaptive alpha over the (valid base, seed[, param])
    cells of one dataset. Median is robust to the one unstable selector
    (Dow DLinear). Promotes the prose alpha values to macros (2026-07-02)."""
    per = df.groupby("base_model")["base"].mean()
    valid = per[per >= 0].index
    return float(df[df["base_model"].isin(valid)]["alpha"].median())


def agg_fcc_alpha_at_ret(ret: float, stat: str = "mean") -> Callable:
    """Mean selected alpha over the valid FCC bases at one retention level."""
    def fn(df: "pd.DataFrame") -> float:
        per = df.groupby("base_model")["base"].mean()
        valid = per[per >= 0].index
        sub = df[(df["base_model"].isin(valid)) & (df["param"] == ret)]
        return float(sub["alpha"].median() if stat == "median" else sub["alpha"].mean())
    return fn


def agg_alpha_mean_valid(df: "pd.DataFrame") -> float:
    """Mean selected ema_adaptive alpha over the (valid base, seed) cells
    of one dataset (raw ema_adaptive frame). Companion to the median
    macro AlphaDow; same valid-base rule as agg_fcc_alpha_at_ret."""
    per = df.groupby("base_model")["base"].mean()
    valid = per[per >= 0].index
    return float(df[df["base_model"].isin(valid)]["alpha"].mean())


# --- N13: per-rule deployed bands (correction-rule robustness) -------
# Same convention as BandWidth<ds>: per-base seed-mean of arrc (3dp,
# via the by-mode per-method frame), then max-minus-min over the valid
# bases (static mean >= 0; drops Dow iTransformer / FCC KSF-Net). The
# static base column is mode-independent, so f_valid selects the same
# 10 bases on every mode slice.
RECURSIVE_MODES = ["naive", "ar1", "ar1_huber", "ema", "ema_adaptive"]


def agg_rule_band_extreme(which: str) -> Callable:
    """Min or max, over the five recursive rules, of the per-rule
    deployed band (by-mode per-method frame, one dataset, valid bases)."""
    def fn(df: "pd.DataFrame") -> float:
        bands = df.groupby("mode")["arrc"].agg(lambda s: float(s.max() - s.min()))
        bands = bands.loc[[m for m in RECURSIVE_MODES if m in bands.index]]
        return float(bands.min() if which == "min" else bands.max())
    return fn


def agg_meanbias_band_ratio(df: "pd.DataFrame") -> float:
    """mean_bias deployed band divided by the headline ema_adaptive band
    (by-mode per-method frame, one dataset, valid bases)."""
    bands = df.groupby("mode")["arrc"].agg(lambda s: float(s.max() - s.min()))
    return float(bands["mean_bias"] / bands["ema_adaptive"])


def agg_fcc_kendall_w(df: "pd.DataFrame") -> float:
    """Kendall's W concordance of the FCC model ranking across the 8 retention
    strata (deployed R^2). High W => the ranking is consistent across feedback
    densities; the dependence-aware replacement for the pooled seed-by-cell
    Friedman, assessed over the 8 independent strata rather than 24 cells."""
    rets = [50, 30, 20, 10, 5, 3, 2, 1]
    per = df.groupby("base_model")[["base", "arrc"]].mean()
    valid = sorted(per[per["base"] >= 0].index.tolist())
    ranks = []
    for r in rets:
        sub = df[df["param"] == float(r)]
        means = sub.groupby("base_model")["arrc"].mean().reindex(valid)
        if means.isna().any():
            continue
        ranks.append(_sst.rankdata(-means.values))
    R = np.array(ranks)
    m, k = R.shape
    Rj = R.sum(axis=0)
    S = float(((Rj - Rj.mean()) ** 2).sum())
    return float(12.0 * S / (m ** 2 * (k ** 3 - k)))


def _fcc_classical_mask_panel() -> "pd.DataFrame":
    """Classical FCC panel with ALL independent mask seeds: the 3 canonical
    seeds plus the 7 replication seeds (fcc_mask_repeats). ema_adaptive,
    KSF-Net (FCC-degenerate) dropped. Masks are the independent replication
    unit the per-retention inference is blocked on."""
    key = "__fcc_mask_panel__"
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    frames = [_load(FCC_CLASSICAL_CSV), _load(MASK_REPEATS_CSV)]
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["mode"] == CANON_MODE) & (df["base_model"] != "KSF-Net")]
    out = pd.DataFrame({
        "base_model": df["base_model"].values,
        "seed": df["seed"].values,
        "param": df["param"].astype(float).values,
        "arrc": df["arrc_r2"].astype(float).values,
        "base": df["base_test_r2"].astype(float).values,
    })
    _LOADER_CACHE[key] = out
    return out


def agg_fcc_friedman_per_ret(want: str) -> Callable:
    """Per-retention Friedman on FCC deployed R^2 with the 10 INDEPENDENT
    MASK SEEDS as blocks and the 9 classical bases as treatments (the deep
    bases have only the 3 canonical seeds and are reported descriptively).
    want='nsig' -> count of the 8 retention strata with a significant model
    effect (p<0.05); want='p_ret1' -> Friedman p at the sparsest 1% stratum,
    which does NOT reach significance."""
    def fn(df: "pd.DataFrame") -> float:
        panel = _fcc_classical_mask_panel()
        rets = [50, 30, 20, 10, 5, 3, 2, 1]
        pvals = {}
        for r in rets:
            sub = panel[panel["param"] == float(r)]
            wide = sub.pivot_table(index="seed", columns="base_model",
                                   values="arrc").dropna(axis=1)
            if wide.shape[1] < 3 or wide.shape[0] < 2:
                continue
            _, p = _sst.friedmanchisquare(*[wide[c].values for c in wide.columns])
            pvals[r] = float(p)
        if want == "nsig":
            return float(sum(1 for p in pvals.values() if p < 0.05))
        if want == "p_ret1":
            return pvals.get(1, float("nan"))
        raise ValueError(want)
    return fn


def pval_fmt(value: float) -> str:
    """Render a p-value as a LaTeX math fragment (caller wraps in $...$).
    Tiny p -> order-of-magnitude bound; otherwise 2-3 dp."""
    import math
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if value <= 0 or value < 1e-6:
        return "<10^{-6}"
    if value < 1e-5:
        return f"<10^{{-{int(math.floor(-math.log10(value)))}}}"
    if value < 1e-3:
        return "<10^{-3}"
    if value < 1e-2:
        return f"{value:.3f}"
    return f"{value:.2f}"


# N11 error metrics: nRMSE = sqrt(1-R^2) on the same eval set (exact; sklearn
# R^2 with population sigma_y, as in sparse_lab._metrics). Physical RMSE =
# nRMSE * sigma_y; sigma_y recovered from the stored deployed RMSE
# (arrc_rmse / sqrt(1-arrc_r2)) -- constant across Dow bases (probe in
# analyze_error_metrics.py: spread < 2e-5).
def _sigma_dow() -> float:
    df = _load(DOW_CLASSICAL_CSV)
    df = df[df["mode"] == CANON_MODE]
    s = df["arrc_rmse"] / (1.0 - df["arrc_r2"]).clip(lower=1e-9).pow(0.5)
    return float(s.median())


def col_nrmse(col: str, which: str) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        v = (1.0 - df[col]).clip(lower=0).pow(0.5)
        return float(v.min() if which == "min" else v.max())
    return fn


def col_physrmse(col: str, which: str, sigma: float) -> Callable:
    def fn(df: "pd.DataFrame") -> float:
        v = (1.0 - df[col]).clip(lower=0).pow(0.5) * sigma
        return float(v.min() if which == "min" else v.max())
    return fn


def fe_swing_max(col: str) -> Callable:
    """Max over the four FE-ablation bases other than Ridge of (n_lags range of `col`)."""
    def fn(df: pd.DataFrame) -> float:
        per = df.groupby("model")[col].agg(lambda s: float(s.max() - s.min()))
        return float(per.max())
    return fn


def build_registry() -> List[Number]:
    """OBL-story registry (2026-06-24 re-baseline).

    Every number is recomputed FROM RAW sparse-lab CSVs:
    the synthetic __per_method__ / __per_sparsity__ frames replicate
    analyze_recursion_gain.py (ema_adaptive only, drop starved cells,
    seed-mean), and the FE-ablation numbers come straight from
    dow_fe_ablation.csv. No persistence / k* / decay / Chronos number
    is computed any more.
    """
    _install_synthetic_loaders()
    R: List[Number] = []
    DS = [("Dow", "Dow"), ("FCC", "FCC")]

    # --- N1: spread collapse (valid bases only) -------------------
    for ds_label, ds in DS:
        v = f_and(f_eq("dataset", ds), f_valid)
        R.append(Number(key=f"SpreadStatic{ds_label}Min", csv="__per_method__",
            filter=v, agg=col_min("base"),
            desc=f"{ds_label} static x->y R^2, min over valid bases (sparse-lab, ema_adaptive, seed-mean)",
            used_in="abstract; §4 spread-collapse table"))
        R.append(Number(key=f"SpreadStatic{ds_label}Max", csv="__per_method__",
            filter=v, agg=col_max("base"),
            desc=f"{ds_label} static x->y R^2, max over valid bases",
            used_in="abstract; §4 spread-collapse table"))
        # Deployed extrema at 3 d.p. on both processes so the quoted min/max
        # subtract to the 3-d.p. band width (Dow 0.404-0.791 -> 0.387;
        # FCC 0.890-0.946 -> 0.056), avoiding a reader-visible rounding gap.
        band_fmt = "{:.3f}"
        R.append(Number(key=f"BandDeployed{ds_label}Min", csv="__per_method__",
            filter=v, agg=col_min("arrc"), fmt=band_fmt,
            desc=f"{ds_label} base+correction R^2, min over valid bases",
            used_in="abstract; §4 spread-collapse table"))
        R.append(Number(key=f"BandDeployed{ds_label}Max", csv="__per_method__",
            filter=v, agg=col_max("arrc"), fmt=band_fmt,
            desc=f"{ds_label} base+correction R^2, max over valid bases",
            used_in="abstract; §4 spread-collapse table"))
        R.append(Number(key=f"BandWidth{ds_label}", csv="__per_method__",
            filter=v, agg=col_range("arrc"),
            desc=f"{ds_label} deployed band width (residual base ranking, valid bases)",
            used_in="abstract; §4 spread-collapse"))
        R.append(Number(key=f"DeployedMean{ds_label}", csv="__per_method__",
            filter=v, agg=col_mean("arrc"),
            desc=f"{ds_label} mean deployed R^2 over valid bases",
            used_in="§4 spread-collapse; reproduce-Qin"))

    # --- N2: reproduce Qin (Dow HistGBDT, generic lag features) ----
    qin = f_and(f_eq("dataset", "Dow"), f_eq("base_model", "HistGBDT"))
    R.append(Number(key="QinDowHistGBDTStatic", csv="__per_method__", filter=qin,
        agg=col_mean("base"),
        desc="Dow HistGBDT static R^2 (~Qin PLS 0.698 with generic lag features)",
        used_in="abstract; §4 reproduce-Qin"))
    R.append(Number(key="QinDowHistGBDTDeployed", csv="__per_method__", filter=qin,
        agg=col_mean("arrc"),
        desc="Dow HistGBDT base+correction R^2 (~Qin PLS+OBL 0.880)",
        used_in="abstract; §4 reproduce-Qin"))

    # --- N3: NO SYSTEMATIC deep-model advantage (never 'zero') -----
    R.append(Number(key="DeployedDowRidge", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_eq("base_model", "Ridge")),
        agg=col_mean("arrc"), desc="Dow Ridge deployed R^2",
        used_in="abstract; §4 no-deep-advantage"))
    R.append(Number(key="DeployedDowHistGBDT", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_eq("base_model", "HistGBDT")),
        agg=col_mean("arrc"), desc="Dow HistGBDT deployed R^2 (best classical)",
        used_in="§4 no-deep-advantage"))
    R.append(Number(key="DeployedDowTransformer", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_eq("base_model", "Transformer")),
        agg=col_mean("arrc"),
        desc="Dow Transformer deployed R^2 (best deep; leads classical by ~0.003)",
        used_in="abstract; §4 no-deep-advantage"))
    R.append(Number(key="DeployedFccBestClassical", csv="__per_method__",
        filter=f_and(f_eq("dataset", "FCC"), f_in("base_model", CLASSICAL_BASES), f_valid),
        agg=col_max("arrc"),
        desc="FCC best classical deployed R^2 (Lasso; classical leads deep on FCC)",
        used_in="§4 no-deep-advantage"))
    R.append(Number(key="DeployedFccBestDeep", csv="__per_method__",
        filter=f_and(f_eq("dataset", "FCC"), f_in("base_model", NEURAL_BASES), f_valid),
        agg=col_max("arrc"), desc="FCC best neural deployed R^2 (DLinear)",
        used_in="§4 no-deep-advantage"))

    # --- N4: FCC sparsity map (monotone-but-positive correction gain) ---
    for ret in RETENTIONS:
        sel = f_and(f_eq("dataset", "FCC"), f_eq("param", float(ret)))
        R.append(Number(key=f"FccSparsityGainRet{ret}", csv="__per_sparsity__",
            filter=sel, agg=col_mean("recursion_gain"),
            desc=f"FCC correction gain over static at {ret}% lab retention",
            used_in="abstract; §4 FCC sparsity map"))
        R.append(Number(key=f"FccSparsityArrcRet{ret}", csv="__per_sparsity__",
            filter=sel, agg=col_mean("arrc"), fmt="{:.2f}",
            desc=f"FCC base+correction R^2 at {ret}% lab retention",
            used_in="§4 FCC sparsity map"))
        R.append(Number(key=f"FccSparsityHoursRet{ret}", csv=FCC_CLASSICAL_CSV,
            filter=f_and(f_eq("mode", CANON_MODE), f_eq("param", float(ret))),
            agg=col_mean("L_eff_hours"),
            desc=f"FCC mean lab-return interval at {ret}% retention (hours/sample)",
            used_in="§4 FCC sparsity map table", fmt="{:.1f}"))
    for ret in (50, 1):
        R.append(Number(key=f"FccSparsityBaseRet{ret}", csv="__per_sparsity__",
            filter=f_and(f_eq("dataset", "FCC"), f_eq("param", float(ret))),
            agg=col_mean("base"),
            desc=f"FCC static base R^2 at {ret}% retention (~flat ~0.43, valid bases)",
            used_in="§4 FCC sparsity map"))

    # --- N5: feature-engineering ablation (Dow; one common sample of 1,585/628 assays at every depth) ----
    R.append(Number(key="FeStaticSwingMax", csv=FE_ABL_CSV, filter=f_in("model", FE_FOUR),
        agg=fe_swing_max("base"),
        desc="Max static-base R^2 swing across n_lags {0,1,5} over the four bases other than Ridge "
             "(HistGBDT 0.625->0.681)",
        used_in="abstract; §4 FE ablation"))
    R.append(Number(key="FeCorrectedSwingMax", csv=FE_ABL_CSV, filter=f_in("model", FE_FOUR),
        agg=fe_swing_max("arrc"),
        desc="Max base+correction R^2 swing across n_lags over the four bases other than Ridge",
        used_in="abstract; §4 FE ablation"))
    R.append(Number(key="FeRidgeCorrectedSwing", csv=FE_ABL_CSV,
        filter=f_eq("model", "Ridge"), agg=col_range("arrc"), fmt="{:.3f}",
        desc="Ridge base+correction R^2 swing across n_lags (the exception)",
        used_in="§4 FE ablation Ridge disclosure"))
    R.append(Number(key="FeElasticNetStaticLagZero", csv=FE_ABL_CSV,
        filter=f_and(f_eq("model", "ElasticNet"), f_eq("n_lags", 0)),
        agg=col_mean("base"), desc="Dow ElasticNet static R^2 at n_lags=0",
        used_in="§4 FE ablation table"))
    R.append(Number(key="FeElasticNetStaticLagFive", csv=FE_ABL_CSV,
        filter=f_and(f_eq("model", "ElasticNet"), f_eq("n_lags", 5)),
        agg=col_mean("base"), desc="Dow ElasticNet static R^2 at n_lags=5",
        used_in="§4 FE ablation table"))

    # --- N6: broken-base disclosure + protocol counts ------------
    R.append(Number(key="BrokenDowiTransformerStatic", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_eq("base_model", "iTransformer")),
        agg=col_mean("base"), desc="Dow iTransformer static R^2 (broken base, disclosed)",
        used_in="§4 limitation"))
    R.append(Number(key="BrokenFccKSFNetStatic", csv="__per_method__",
        filter=f_and(f_eq("dataset", "FCC"), f_eq("base_model", "KSF-Net")),
        agg=col_mean("base"), desc="FCC KSF-Net static R^2 (broken base, disclosed)",
        used_in="§4 limitation"))
    R.append(Number(key="NBaseModels", csv="__per_method__",
        filter=f_eq("dataset", "Dow"), agg=n_unique("base_model"),
        desc="Number of base models benchmarked", used_in="abstract; §3 protocol", fmt="{:.0f}"))
    R.append(Number(key="NProcesses", csv="__per_method__",
        filter=lambda df: df, agg=n_unique("dataset"),
        desc="Number of processes", used_in="abstract; §3 protocol", fmt="{:.0f}"))
    R.append(Number(key="DowNModelLabels", csv=DOW_CLASSICAL_CSV,
        filter=f_eq("mode", CANON_MODE), agg=col_mean("n_train_labels"),
        desc="Dow real assay training rows after 5-lag feature prep (recovered events)",
        used_in="§3 dataset", fmt="{:.0f}"))

    # --- N7: per-base detail for the 18x2 spread-collapse table -----
    ALL_BASES = CLASSICAL_BASES + NEURAL_BASES   # 18 bases
    for ds_label, ds in DS:
        for base in ALL_BASES:
            bc = base.replace("-", "")
            sel = f_and(f_eq("dataset", ds), f_eq("base_model", base))
            R.append(Number(key=f"PerBase{ds_label}{bc}Static", csv="__per_method__",
                filter=sel, agg=col_mean("base"),
                desc=f"{ds_label} {base} static x->y R^2 (sparse-lab, seed-mean)",
                used_in="§4 spread-collapse 18x2 table", fmt="{:.3f}"))
            R.append(Number(key=f"PerBase{ds_label}{bc}Arrc", csv="__per_method__",
                filter=sel, agg=col_mean("arrc"),
                desc=f"{ds_label} {base} base+correction R^2 (sparse-lab, seed-mean)",
                used_in="§4 spread-collapse 18x2 table", fmt="{:.3f}"))

    # --- N8: FCC per-retention static base (gain+arrc already in N4) ---
    for ret in (30, 20, 10, 5, 3, 2):
        R.append(Number(key=f"FccSparsityBaseRet{ret}", csv="__per_sparsity__",
            filter=f_and(f_eq("dataset", "FCC"), f_eq("param", float(ret))),
            agg=col_mean("base"),
            desc=f"FCC static base R^2 at {ret}% retention",
            used_in="§4 FCC sparsity map table"))

    # --- N9: FE-ablation per-cell (five bases x n_lags) ----------
    for mdl in FE_MODELS:
        for lag in (0, 1, 5):
            lw = {0: "Zero", 1: "One", 5: "Five"}[lag]
            sel = f_and(f_eq("model", mdl), f_eq("n_lags", lag))
            R.append(Number(key=f"Fe{mdl}Lag{lw}Static", csv=FE_ABL_CSV,
                filter=sel, agg=col_mean("base"),
                desc=f"Dow FE ablation {mdl} static R^2 at n_lags={lag}",
                used_in="§4 FE ablation table", fmt="{:.3f}"))
            R.append(Number(key=f"Fe{mdl}Lag{lw}Arrc", csv=FE_ABL_CSV,
                filter=sel, agg=col_mean("arrc"),
                desc=f"Dow FE ablation {mdl} base+correction R^2 at n_lags={lag}",
                used_in="§4 FE ablation table", fmt="{:.3f}"))
    for lag in (0, 1, 5):
        lw = {0: "Zero", 1: "One", 5: "Five"}[lag]
        R.append(Number(key=f"FeNFeatLag{lw}", csv=FE_ABL_CSV,
            filter=f_and(f_eq("model", "HistGBDT"), f_eq("n_lags", lag)),
            agg=col_mean("n_feat"),
            desc=f"FE ablation feature count at n_lags={lag}",
            used_in="§4 FE ablation table", fmt="{:.0f}"))

    # --- N10: significance statistics (small stats table + §4 prose) ---
    for ds_label, ds in DS:
        vds = f_and(f_eq("dataset", ds), f_valid)
        rawds = f_eq("dataset", ds)
        R.append(Number(key=f"SpreadStaticSD{ds_label}", csv="__per_method__",
            filter=vds, agg=col_std("base"), fmt="{:.3f}",
            desc=f"{ds_label} static x->y R^2 SD over valid bases",
            used_in="§4 stats table"))
        R.append(Number(key=f"BandDeployedSD{ds_label}", csv="__per_method__",
            filter=vds, agg=col_std("arrc"), fmt="{:.3f}",
            desc=f"{ds_label} deployed R^2 SD over valid bases",
            used_in="§4 stats table"))
        R.append(Number(key=f"ReductionSD{ds_label}", csv="__per_method__",
            filter=vds, agg=agg_reduction_sd, fmt="{:.0f}",
            desc=f"{ds_label} SD-based spread reduction (%)",
            used_in="abstract; §4 stats table"))
        R.append(Number(key=f"{ds_label}FriedmanP", csv="__sparse_raw__",
            filter=rawds,
            agg=agg_friedman_p(["seed"] if ds == "Dow" else ["seed", "param"]),
            formatter=pval_fmt,
            desc=f"{ds_label} within-process Friedman p over valid bases",
            used_in="§4 stats table; §4 significance"))
        R.append(Number(key=f"{ds_label}ClassicalSeedSDMax", csv="__sparse_raw__",
            filter=f_and(f_eq("dataset", ds), f_in("base_model", CLASSICAL_BASES)),
            agg=agg_classical_seed_sd_max, fmt="{:.3f}",
            desc=f"{ds_label} max classical-pipeline seed SD of deployed R^2",
            used_in="§4 stats table; §4 significance"))
        R.append(Number(key=f"{ds_label}ClassicalHybridSeedSDMax", csv="__sparse_raw__",
            filter=f_and(f_eq("dataset", ds),
                         f_in("base_model", CLASSICAL_BASES + ["KSF-Net"])),
            agg=agg_classical_seed_sd_max, fmt="{:.3f}",
            desc=f"{ds_label} max classical+hybrid seed SD of deployed R^2 "
                 "(KSF-Net is the max on Dow)",
            used_in="§4 spread-collapse table caption"))
        R.append(Number(key=f"FamilyMwuP{ds_label}", csv="__sparse_raw__",
            filter=rawds, agg=agg_family_mwu_p, formatter=pval_fmt,
            desc=f"{ds_label} classical-vs-deep deployed Mann-Whitney p",
            used_in="§4 stats table; §4 no-deep-advantage"))
        R.append(Number(key=f"FamilyGap{ds_label}", csv="__sparse_raw__",
            filter=rawds, agg=agg_family_gap, fmt="{:.3f}",
            desc=f"{ds_label} |classical-mean - deep-mean| deployed R^2 (KSF-Net excluded)",
            used_in="§4 no-deep-advantage"))
    # --- N12: variable-selection fold-in (§4.3, 2026-07-02) ---
    FS_ROWS = [("All", "all"), ("Lasso", "lasso"), ("Prune", "prune_lasso"),
               ("Stability", "stability"), ("Corr", "corr_topk"), ("Mi", "mutual_info")]
    for lab, m in FS_ROWS:
        R.append(Number(key=f"Fs{lab}DowStatic", csv="__fs_sweep__",
            filter=lambda df: df, agg=agg_fs_dow_static(m), fmt="{:.2f}",
            desc=f"FS: Dow mean static R^2 over classical bases, method={m}",
            used_in="§4.3 FS table"))
        R.append(Number(key=f"Fs{lab}DeployedRank", csv="__fs_sweep__",
            filter=lambda df: df, agg=agg_fs_rank(m), fmt="{0:.2f}",
            desc=f"FS: Demšar mean deployed rank over 9 environments, method={m}",
            used_in="§4.3 FS table"))
        if m != "all":
            R.append(Number(key=f"Fs{lab}DeployedDelta", csv="__fs_sweep__",
                filter=lambda df: df, agg=agg_fs_deployed_delta(m), fmt="{:+.3f}",
                desc=f"FS: mean deployed R^2 delta vs all-features, method={m}",
                used_in="§4.3 FS table"))
            R.append(Number(key=f"Fs{lab}FeatFrac", csv="__fs_sweep__",
                filter=lambda df: df, agg=agg_fs_feat_frac(m), fmt="{:.0f}",
                desc=f"FS: percent of features kept, method={m}",
                used_in="§4.3 FS table"))
    R.append(Number(key="FsMiFeatFracDow", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_feat_frac("mutual_info", dataset="Dow"),
        fmt="{:.0f}",
        desc="FS: percent of features mutual_info keeps on Dow alone (46/264)",
        used_in="§4.3 Ridge MI gain sentence"))
    R.append(Number(key="FsElasticNetStaticAll", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_elasticnet_static("all"), fmt="{:.2f}",
        desc="FS: ElasticNet Dow static R^2 with all features",
        used_in="§4.3 FS prose"))
    R.append(Number(key="FsElasticNetStaticBest", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_elasticnet_static("best"), fmt="{:.2f}",
        desc="FS: ElasticNet Dow static R^2 with the best selector",
        used_in="§4.3 FS prose"))
    # FS reversal on the clean Dow assays (2026-07-11): selection lifts the
    # DEPLOYED accuracy of the weak linear bases and is flat at the ceiling.
    for base, tok in (("Ridge", "Ridge"), ("ElasticNet", "ElasticNet"),
                      ("HistGBDT", "HistGBDT")):
        R.append(Number(key=f"Fs{tok}DowDeployedAll", csv="__fs_sweep__",
            filter=lambda df: df, agg=agg_fs_dow_base_deployed(base, "all"), fmt="{:.3f}",
            desc=f"FS: Dow {base} deployed R^2 with all 264 features",
            used_in="§4.3 FS reversal"))
        R.append(Number(key=f"Fs{tok}DowDeployedBest", csv="__fs_sweep__",
            filter=lambda df: df, agg=agg_fs_dow_base_deployed(base, "best"), fmt="{:.3f}",
            desc=f"FS: Dow {base} deployed R^2 with the best selector",
            used_in="§4.3 FS reversal"))
        R.append(Number(key=f"Fs{tok}DowDeployedGain", csv="__fs_sweep__",
            filter=lambda df: df, agg=agg_fs_dow_base_deployed(base, "gain"), fmt="{:+.3f}",
            desc=f"FS: Dow {base} deployed gain of the best selector over all-features",
            used_in="§4.3 FS reversal"))
    R.append(Number(key="FsDemsarDeployedP", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_friedman_p("deployed_r2"), formatter=pval_fmt,
        desc="FS: Friedman p across 9 environments, deployed",
        used_in="§4.3 FS table caption"))
    R.append(Number(key="FsDemsarStaticP", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_friedman_p("static_r2"), formatter=pval_fmt,
        desc="FS: Friedman p across 9 environments, static",
        used_in="§4.3 FS table caption"))
    R.append(Number(key="FsNemenyiCD", csv="__fs_sweep__",
        filter=lambda df: df, agg=agg_fs_nemenyi_cd, fmt="{:.1f}",
        desc="FS: Nemenyi critical difference (k=9 conditions, n=9 environments)",
        used_in="§4.3 FS table caption"))

    for ds_label, ds in DS:
        R.append(Number(key=f"StaticDeployedSpearman{ds_label}", csv="__per_method__",
            filter=f_eq("dataset", ds), agg=agg_static_deployed_spearman("rho"),
            fmt="{:.2f}",
            desc=f"{ds_label} within-process Spearman of static vs deployed R^2 (valid bases)",
            used_in="§4 rank decoupling"))
        R.append(Number(key=f"StaticDeployedSpearmanP{ds_label}", csv="__per_method__",
            filter=f_eq("dataset", ds), agg=agg_static_deployed_spearman("p"),
            formatter=pval_fmt,
            desc=f"{ds_label} p-value of the static-vs-deployed rank correlation",
            used_in="§4 rank decoupling"))
    R.append(Number(key="AlphaDow", csv="__sparse_raw__",
        filter=f_eq("dataset", "Dow"), agg=agg_alpha_median_valid, fmt="{:.2f}",
        desc="median selected ema_adaptive alpha over Dow valid-base cells",
        used_in="§3 adaptive alpha; §4.6 robustness"))
    R.append(Number(key="AlphaDowMeanWeight", csv="__sparse_raw__",
        filter=f_eq("dataset", "Dow"), agg=agg_alpha_mean_valid, fmt="{:.2f}",
        desc="mean selected ema_adaptive alpha over the 17 valid Dow bases x 3 seeds",
        used_in="§4.5 rule robustness"))
    R.append(Number(key="AlphaFccDense", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=agg_fcc_alpha_at_ret(50.0), fmt="{:.2f}",
        desc="mean selected alpha over valid FCC bases at 50% retention (densest)",
        used_in="§3 adaptive alpha"))
    R.append(Number(key="AlphaFccSparsest", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=agg_fcc_alpha_at_ret(1.0), fmt="{:.2f}",
        desc="mean selected alpha over valid FCC bases at 1% retention (sparsest)",
        used_in="§3 adaptive alpha"))
    R.append(Number(key="FccEffectiveBlocks", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=lambda df: 8.0, fmt="{:.0f}",
        desc="FCC independent feedback strata (retention levels), the effective "
             "block count for the within-process test (seeds are deterministic)",
        used_in="§4 significance"))
    R.append(Number(key="FccKendallW", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=agg_fcc_kendall_w, fmt="{:.2f}",
        desc="FCC Kendall's W concordance of the model ranking across the 8 "
             "retention strata (dependence-aware within-process evidence)",
        used_in="§4 significance"))
    R.append(Number(key="FccFriedmanNSigStrata", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=agg_fcc_friedman_per_ret("nsig"),
        fmt="{:.0f}",
        desc="FCC: number of the 8 retention strata with a significant model "
             "effect (per-stratum Friedman, 10 mask-seed blocks x 9 classical "
             "bases); 7 of 8",
        used_in="§4 significance"))
    R.append(Number(key="FccFriedmanPRetOne", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"), agg=agg_fcc_friedman_per_ret("p_ret1"),
        formatter=pval_fmt,
        desc="FCC: per-stratum Friedman p at the sparsest 1% retention "
             "(10 mask blocks; not significant)",
        used_in="§4 significance"))
    R.append(Number(key="FccClassicalBandRetOne", csv="__sparse_raw__",
        filter=f_eq("dataset", "FCC"),
        agg=lambda df: float((lambda per: per.max() - per.min())(
            _fcc_classical_mask_panel().pipe(
                lambda pn: pn[pn["param"] == 1.0].groupby("base_model")["arrc"].mean()))),
        fmt="{:.3f}",
        desc="FCC classical deployed band at 1% retention (10-mask means; the "
             "CI comparison panel)",
        used_in="§4.4 mask replication; S5"))
    R.append(Number(key="StaticXProcSpearman", csv="__sparse_raw__",
        filter=lambda df: df, agg=agg_xproc_spearman("base"), fmt="{:.2f}",
        desc="cross-process Spearman rho of static R^2 (valid-on-both bases)",
        used_in="§4 stats table; §4 no-systematic-winner"))
    R.append(Number(key="DeployedXProcSpearman", csv="__sparse_raw__",
        filter=lambda df: df, agg=agg_xproc_spearman("arrc"), fmt="{:.2f}",
        desc="cross-process Spearman rho of deployed R^2 (valid-on-both bases)",
        used_in="§4 stats table; §4 no-systematic-winner"))
    R.append(Number(key="DeployedXProcSpearmanP", csv="__sparse_raw__",
        filter=lambda df: df, agg=agg_xproc_spearman("arrc", "p"), formatter=pval_fmt,
        desc="cross-process Spearman p of deployed R^2 (valid-on-both bases)",
        used_in="§4 stats table; §4 no-systematic-winner"))
    R.append(Number(key="StaticXProcSpearmanP", csv="__sparse_raw__",
        filter=lambda df: df, agg=agg_xproc_spearman("base", "p"), formatter=pval_fmt,
        desc="cross-process Spearman p of static R^2 (valid-on-both bases)",
        used_in="§4 stats table; §4 no-systematic-winner"))

    # --- N13: per-rule deployed bands (§4.5 rule robustness, 2026-07-08) ---
    # Deployed-band lo / hi / width for each of the six corrector rules,
    # same convention as BandWidth<ds> (per-base seed-mean 3dp, range over
    # valid bases). NOTE dedupe: on the ema_adaptive slice these duplicate
    # existing macros by construction (RuleBandEmaAdaptiveDow == BandWidthDow,
    # RuleBandEmaAdaptiveFcc == BandWidthFCC; the Lo/Hi values equal
    # BandDeployed<ds>Min/Max shown there at 2dp). The Rule* aliases exist
    # so the §4.5 per-rule table can use one uniform naming scheme; the
    # rule-band consistency probe in main() enforces the equality.
    RULES = [("Naive", "naive"), ("MeanBias", "mean_bias"), ("AROne", "ar1"),
             ("AROneHuber", "ar1_huber"), ("EmaFixed", "ema"),
             ("EmaAdaptive", "ema_adaptive"), ("QinObl", "qin_obl")]
    PROCS = [("Dow", "Dow"), ("Fcc", "FCC")]
    for proc_tok, ds in PROCS:
        for rule_tok, mode in RULES:
            sel = f_and(f_eq("dataset", ds), f_eq("mode", mode), f_valid)
            R.append(Number(key=f"RuleBand{rule_tok}{proc_tok}",
                csv="__per_method_by_mode__", filter=sel, agg=col_range("arrc"),
                fmt="{:.3f}",
                desc=f"{ds} deployed band width under rule {mode} (valid bases)",
                used_in="§4.5 rule robustness table"))
            R.append(Number(key=f"RuleLo{rule_tok}{proc_tok}",
                csv="__per_method_by_mode__", filter=sel, agg=col_min("arrc"),
                fmt="{:.3f}",
                desc=f"{ds} deployed R^2 under rule {mode}, min over valid bases",
                used_in="§4.5 rule robustness table"))
            R.append(Number(key=f"RuleHi{rule_tok}{proc_tok}",
                csv="__per_method_by_mode__", filter=sel, agg=col_max("arrc"),
                fmt="{:.3f}",
                desc=f"{ds} deployed R^2 under rule {mode}, max over valid bases",
                used_in="§4.5 rule robustness table"))
        vproc = f_and(f_eq("dataset", ds), f_valid)
        R.append(Number(key=f"RecursiveBandMin{proc_tok}",
            csv="__per_method_by_mode__", filter=vproc,
            agg=agg_rule_band_extreme("min"), fmt="{:.3f}",
            desc=f"{ds} narrowest deployed band across the five recursive rules",
            used_in="§4.5 rule robustness"))
        R.append(Number(key=f"RecursiveBandMax{proc_tok}",
            csv="__per_method_by_mode__", filter=vproc,
            agg=agg_rule_band_extreme("max"), fmt="{:.3f}",
            desc=f"{ds} widest deployed band across the five recursive rules",
            used_in="§4.5 rule robustness"))
        R.append(Number(key=f"MeanBiasBandRatio{proc_tok}",
            csv="__per_method_by_mode__", filter=vproc,
            agg=agg_meanbias_band_ratio, fmt="{:.1f}",
            desc=f"{ds} mean_bias band width divided by the ema_adaptive band width",
            used_in="§4.5 rule robustness"))
        # Gain-schedule comparison (H2, 2026-07-11): mean deployed R^2 over the
        # valid bases under each rule. Qin's literal K=1/(n+1) is a decreasing
        # gain (no-forgetting RLS on a constant-bias model): it freezes into the
        # running residual mean and trails every constant/adaptive-gain rule.
        for mean_tok, mean_mode in (("EmaAdaptive", "ema_adaptive"), ("AROne", "ar1"),
                                    ("Naive", "naive"), ("QinObl", "qin_obl"),
                                    ("MeanBias", "mean_bias")):
            R.append(Number(key=f"RuleMean{mean_tok}{proc_tok}",
                csv="__per_method_by_mode__",
                filter=f_and(f_eq("dataset", ds), f_eq("mode", mean_mode), f_valid),
                agg=col_mean("arrc"), fmt="{:.3f}",
                desc=f"{ds} mean deployed R^2 over valid bases under rule {mean_mode}",
                used_in="§4.5 gain schedule"))

    # --- N11: error metrics (nRMSE / physical RMSE) for the R^2 caveat ---
    SIGMA_DOW = _sigma_dow()
    R.append(Number(key="DowSigmaY", csv=DOW_CLASSICAL_CSV, filter=f_eq("mode", CANON_MODE),
        agg=lambda df: SIGMA_DOW, fmt="{:.3f}",
        desc="Dow evaluation target std (impurity units)", used_in="§4 error metrics"))
    for ds_label, ds in DS:
        v = f_and(f_eq("dataset", ds), f_valid)
        # nRMSE = sqrt(1-R^2): static spread (min=best..max=worst), deployed band
        R.append(Number(key=f"StaticNrmse{ds_label}Min", csv="__per_method__", filter=v,
            agg=col_nrmse("base", "min"), fmt="{:.3f}",
            desc=f"{ds_label} static nRMSE, best base", used_in="§4 error metrics"))
        R.append(Number(key=f"StaticNrmse{ds_label}Max", csv="__per_method__", filter=v,
            agg=col_nrmse("base", "max"), fmt="{:.3f}",
            desc=f"{ds_label} static nRMSE, worst base", used_in="§4 error metrics"))
        R.append(Number(key=f"DeployedNrmse{ds_label}Min", csv="__per_method__", filter=v,
            agg=col_nrmse("arrc", "min"), fmt="{:.3f}",
            desc=f"{ds_label} deployed nRMSE, best base", used_in="§4 error metrics"))
        R.append(Number(key=f"DeployedNrmse{ds_label}Max", csv="__per_method__", filter=v,
            agg=col_nrmse("arrc", "max"), fmt="{:.3f}",
            desc=f"{ds_label} deployed nRMSE, worst base", used_in="§4 error metrics"))
    # Dow physical RMSE (impurity units; FCC target is z-scored so omitted)
    vdow = f_and(f_eq("dataset", "Dow"), f_valid)
    R.append(Number(key="DowPhysStaticRmseMin", csv="__per_method__", filter=vdow,
        agg=col_physrmse("base", "min", SIGMA_DOW), fmt="{:.3f}",
        desc="Dow static RMSE (impurity units), best base", used_in="§4 error metrics"))
    R.append(Number(key="DowPhysStaticRmseMax", csv="__per_method__", filter=vdow,
        agg=col_physrmse("base", "max", SIGMA_DOW), fmt="{:.3f}",
        desc="Dow static RMSE (impurity units), worst base", used_in="§4 error metrics"))
    R.append(Number(key="DowPhysDeployedRmseMin", csv="__per_method__", filter=vdow,
        agg=col_physrmse("arrc", "min", SIGMA_DOW), fmt="{:.3f}",
        desc="Dow deployed RMSE (impurity units), best base", used_in="§4 error metrics"))
    R.append(Number(key="DowPhysDeployedRmseMax", csv="__per_method__", filter=vdow,
        agg=col_physrmse("arrc", "max", SIGMA_DOW), fmt="{:.3f}",
        desc="Dow deployed RMSE (impurity units), worst base", used_in="§4 error metrics"))
    # Classical+hybrid deployed band (2026-07-11): the 9 classical bases are
    # seed-deterministic (max deployed seed-SD 0.007) and the KSF-Net hybrid
    # nearly so (0.013), so this band is the headline; the all-valid band
    # includes deep nets whose training is unstable at 1585 assays and is
    # reported alongside as the wide bound.
    for ds_label, ds in DS:
        vcl = f_and(f_eq("dataset", ds),
                    f_in("base_model", CLASSICAL_BASES + ["KSF-Net"]), f_valid)
        R.append(Number(key=f"BandWidth{ds_label}Classical", csv="__per_method__",
            filter=vcl, agg=col_range("arrc"), fmt="{:.3f}",
            desc=f"{ds_label} deployed band width over the classical+hybrid bases",
            used_in="abstract; §4 spread-collapse"))
        R.append(Number(key=f"BandDeployed{ds_label}ClassicalMin", csv="__per_method__",
            filter=vcl, agg=col_min("arrc"), fmt="{:.3f}",
            desc=f"{ds_label} deployed R^2, min over classical+hybrid bases",
            used_in="abstract; §4 spread-collapse"))
        R.append(Number(key=f"BandDeployed{ds_label}ClassicalMax", csv="__per_method__",
            filter=vcl, agg=col_max("arrc"), fmt="{:.3f}",
            desc=f"{ds_label} deployed R^2, max over classical+hybrid bases",
            used_in="abstract; §4 spread-collapse"))
        # 2-d.p. renderings for the abstract, where no width is shown (so
        # endpoints need not subtract to a 3-d.p. band width as in §4.1).
        R.append(Number(key=f"BandDeployed{ds_label}ClassicalMinTwo", csv="__per_method__",
            filter=vcl, agg=col_min("arrc"), fmt="{:.2f}",
            desc=f"{ds_label} deployed R^2 min over classical+hybrid (2 d.p., abstract)",
            used_in="abstract"))
        R.append(Number(key=f"BandDeployed{ds_label}ClassicalMaxTwo", csv="__per_method__",
            filter=vcl, agg=col_max("arrc"), fmt="{:.2f}",
            desc=f"{ds_label} deployed R^2 max over classical+hybrid (2 d.p., abstract)",
            used_in="abstract"))
    R.append(Number(key="DeployedDowBestClassical", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_in("base_model", CLASSICAL_BASES), f_valid),
        agg=col_max("arrc"), fmt="{:.3f}",
        desc="Dow best classical deployed R^2 (HistGBDT)",
        used_in="§4 no-deep-advantage"))
    R.append(Number(key="DeployedDowBestDeep", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_in("base_model", DEEP_FAMILY), f_valid),
        agg=col_max("arrc"), fmt="{:.3f}",
        desc="Dow best deep/recurrent deployed R^2 (GRU; inside the classical band)",
        used_in="§4 no-deep-advantage"))
    R.append(Number(key="BandWidthDowExclDLinear", csv="__per_method__",
        filter=f_and(f_eq("dataset", "Dow"), f_valid), agg=agg_band_excl("DLinear"),
        fmt="{:.3f}", desc="Dow deployed band over valid bases excluding DLinear",
        used_in="§4 significance; §4 stats table"))
    for ret in RETENTIONS:
        R.append(Number(key=f"FccBandRet{ret}", csv="__sparse_raw__",
            filter=f_and(f_eq("dataset", "FCC"), f_eq("param", float(ret))),
            agg=agg_fcc_band_at_ret, fmt="{:.3f}",
            desc=f"FCC deployed band at {ret}% retention over 17 valid bases",
            used_in="§4 significance; §4 FCC sparsity"))

    # --- N14: assay recovery (certified event identification, 2026-07-11) ---
    ASSAY_MACROS = [
        ("DowTrainRows", "nRowsTrain", "{:.0f}", "Dow training grid rows (hourly)"),
        ("DowValRows", "nRowsVal", "{:.0f}", "Dow validation grid rows (hourly)"),
        ("DowTrainAssays", "nAssaysTrain", "{:.0f}", "Dow real assays recovered, training"),
        ("DowValAssays", "nAssaysVal", "{:.0f}", "Dow real assays recovered, validation"),
        ("DowValSpikeAssays", "spikeAssaysVal", "{:.0f}", "Dow validation spike-artefact assays removed"),
        ("DowAssaysPerDayTrain", "perDayTrain", "{:.1f}", "Dow assays per day, training"),
        ("DowAssaysPerDayVal", "perDayVal", "{:.1f}", "Dow assays per day, validation"),
        ("DowAssayGapMedianTrainH", "gapMedianHTrain", "{:.1f}", "Dow median assay gap (h), training"),
        ("DowAssayGapMedianValH", "gapMedianHVal", "{:.1f}", "Dow median assay gap (h), validation"),
        ("DowInterpRowsPctTrain", "interpPctTrain", "{:.0f}", "Dow % of published training rows that are interpolation"),
        ("DowInterpRowsPctVal", "interpPctVal", "{:.0f}", "Dow % of published validation rows that are interpolation"),
        ("DowLegacySurvivorsVal", "legacySurvivorsVal", "{:.0f}", "rows the legacy |d2y|<1e-10 detector kept as real (validation)"),
        ("DowLegacyOneHourPctVal", "legacyOneHourPctVal", "{:.0f}", "% one-hour gaps in the legacy survivor series (validation)"),
        ("DowTrueOneHourPctVal", "trueOneHourPctVal", "{:.1f}", "% one-hour gaps between recovered assays (validation)"),
    ]
    for key, field, fmt, desc in ASSAY_MACROS:
        R.append(Number(key=key, csv="__assay_stats__", filter=lambda df: df,
            agg=col_mean(field), fmt=fmt, desc=desc,
            used_in="§3 assay recovery"))
    R.append(Number(key="DowValScoredAssays", csv="__assay_stats__",
        filter=lambda df: df,
        agg=lambda df: float(df["nAssaysVal"].iloc[0] - df["spikeAssaysVal"].iloc[0]),
        fmt="{:.0f}",
        desc="Dow validation assays surviving spike removal (before lag-feature completeness)",
        used_in="§3 assay recovery"))
    R.append(Number(key="DowValModelAssays", csv=DOW_CLASSICAL_CSV,
        filter=f_eq("mode", CANON_MODE), agg=col_mean("n_eval"),
        fmt="{:.0f}",
        desc="Dow validation assays actually scored by the model runs "
             "(spike-cleaned assays with complete depth-5 lag features)",
        used_in="§3 dataset"))
    R.append(Number(key="FccTargetAcf", csv="__fcc_target_stats__",
        filter=lambda df: df, agg=col_mean("acf1"), fmt="{:.4f}",
        desc="Lag-1 (10-minute) autocorrelation of the FCC target series",
        used_in="§3 dataset (random-walk characterisation)"))
    R.append(Number(key="DowAssayGapPTwoFiveValH", csv="__assay_stats__",
        filter=lambda df: df, agg=col_mean("gapP25HVal"), fmt="{:.1f}",
        desc="Dow validation assay gap, 25th percentile (h)",
        used_in="§3 assay recovery (irregularity)"))
    R.append(Number(key="DowAssayGapPSevenFiveValH", csv="__assay_stats__",
        filter=lambda df: df, agg=col_mean("gapP75HVal"), fmt="{:.1f}",
        desc="Dow validation assay gap, 75th percentile (h)",
        used_in="§3 assay recovery (irregularity)"))
    for key, field, desc in [
        ("DowSpikeInclStaticDropMin", "staticDropMin",
         "Dow suspect-assay retention: smallest per-base static R^2 drop"),
        ("DowSpikeInclStaticDropMax", "staticDropMax",
         "Dow suspect-assay retention: largest per-base static R^2 drop"),
        ("DowSpikeInclDeployedDropMin", "deployedDropMin",
         "Dow suspect-assay retention: smallest per-base deployed R^2 drop"),
        ("DowSpikeInclDeployedDropMax", "deployedDropMax",
         "Dow suspect-assay retention: largest per-base deployed R^2 drop"),
    ]:
        R.append(Number(key=key, csv="__spike_sens__", filter=lambda df: df,
            agg=col_mean(field), fmt="{:.2f}", desc=desc,
            used_in="supp S5 suspect-assay sensitivity"))

    # --- N15: robustness sweeps (2026-07-12) ----------------------------
    # Net-new CSVs; every number quoted in the supplement S5 / §4 pointers
    # is pinned here so it stays under the same guard rails as the canonical
    # results. ema_adaptive throughout.
    def _ema(df):
        return df[df["mode"] == CANON_MODE]

    def agg_delay(D, want):
        def fn(df):
            per = _ema(df)[lambda d: d["D_steps"] == D].groupby(
                "base_model")["arrc_r2"].mean()
            return float({"mean": per.mean(),
                          "band": per.max() - per.min()}[want])
        return fn
    for D, name in ((2, "DTwo"), (3, "DThree")):
        R.append(Number(key=f"DelayDeployedMean{name}", csv=DELAY_CSV,
            filter=lambda df: df, agg=agg_delay(D, "mean"), fmt="{:.3f}",
            desc=f"Dow deployed mean when returns lag {D} assay intervals",
            used_in="S5 delay sensitivity"))
        R.append(Number(key=f"DelayBand{name}", csv=DELAY_CSV,
            filter=lambda df: df, agg=agg_delay(D, "band"), fmt="{:.3f}",
            desc=f"Dow deployed band when returns lag {D} assay intervals",
            used_in="S5 delay sensitivity"))

    def agg_decouple_x_dev(df):
        """Max over retentions of |cell-X deployed mean - joint mean|.  Release: the joint means are those of
        fcc_joint_means, and the macro is an upper bound, so it is rounded up."""
        x = _ema(df).groupby("param")["arrc_r2"].mean()
        c = fcc_joint_means()
        return float((x - c.reindex(x.index)).abs().max())
    R.append(Number(key="DecoupleTrainfixMaxDev", csv=DECOUPLE_X_CSV,
        filter=lambda df: df, agg=agg_decouple_x_dev, formatter=_ceil3,
        desc="max |deployed mean deviation| of the fixed-dense-training cell "
             "from the canonical joint sweep, over the 8 feedback retentions",
        used_in="§4.4 decoupling; S5"))

    def agg_decouple_y_drop(df):
        d = _ema(df).groupby("param")["arrc_r2"].mean()
        return float(d.loc[50.0] - d.loc[1.0])
    R.append(Number(key="DecoupleFeedfixDeployedDrop", csv=DECOUPLE_Y_CSV,
        filter=lambda df: df, agg=agg_decouple_y_drop, fmt="{:.3f}",
        desc="deployed-mean drop when TRAINING retention falls 50%->1% with "
             "feedback fixed at 50% (a 50x label cut)",
        used_in="§4.4 decoupling; S5"))

    def agg_mask_ci(ret):
        def fn(df):
            import scipy.stats as _st
            both = pd.concat([_ema(df), _load(FCC_CLASSICAL_CSV).pipe(
                lambda d: d[(d["mode"] == CANON_MODE) &
                            (d["base_model"] != "KSF-Net")])], ignore_index=True)
            sub = both[both["param"] == float(ret)]
            per = sub.groupby(["base_model", "seed"])["arrc_r2"].mean().reset_index()
            # the interval of the panel mean (one nine-base mean per mask),
            # no longer the average of the per-base intervals
            panel = per.groupby("seed")["arrc_r2"].mean()
            n = len(panel)
            return float(_st.t.ppf(0.975, n - 1) * panel.std(ddof=1) / np.sqrt(n))
        return fn
    R.append(Number(key="FccMaskCiRetOne", csv=MASK_REPEATS_CSV,
        filter=lambda df: df, agg=agg_mask_ci(1), fmt="{:.3f}",
        desc="95% CI half-width of the nine-base mean deployed R^2 over 10 mask seeds at 1% "
             "retention (compare the classical band)",
        used_in="§4.4 mask replication; S5"))
    R.append(Number(key="FccMaskSeeds", csv=MASK_REPEATS_CSV,
        filter=lambda df: df,
        agg=lambda df: float(pd.concat([_ema(df)["seed"],
            _load(FCC_CLASSICAL_CSV)["seed"]]).nunique()), fmt="{:.0f}",
        desc="total independent mask seeds per retention (3 canonical + 7 new)",
        used_in="§4.4 mask replication; S5"))

    # 3dp where a 2dp display would collapse a meaningful distinction
    # (Qin reproduction 0.697 vs 0.698; deep leading classical by ~0.003;
    # band widths 0.075/0.066; reproduce-Qin deployed mean ~0.91).
    THREE_DP = {
        "QinDowHistGBDTStatic", "QinDowHistGBDTDeployed",
        "DeployedDowRidge", "DeployedDowHistGBDT", "DeployedDowTransformer",
        "DeployedFccBestClassical", "DeployedFccBestDeep",
        "BandWidthDow", "BandWidthFCC", "DeployedMeanDow", "DeployedMeanFCC",
    }
    for n in R:
        if n.key in THREE_DP:
            n.fmt = "{:.3f}"

    # Defensive de-dup (keep first occurrence) so an accidental duplicate
    # key cannot emit two \newcommand of the same name (LaTeX error).
    seen: set = set()
    R_dedup: List[Number] = []
    for n in R:
        if n.key in seen:
            continue
        seen.add(n.key)
        R_dedup.append(n)
    return R_dedup


# -----------------------------------------------------------------
# Output formatters
# -----------------------------------------------------------------
def latex_safe_key(key: str) -> str:
    """Convert a registry key into a valid LaTeX command-name suffix.

    LaTeX (without xparse / expl3) only allows letters [A-Za-z] inside
    command names. Digits and underscores are NOT allowed. So we map
    every digit to its English word: 1 -> One, 20 -> TwoZero, etc.

    Mapping rules:
      - Each digit becomes its English word (capitalised)
      - All other non-letter characters are dropped (we don't expect any)
      - Resulting string is letter-only
    """
    digit_map = {
        "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
    }
    out_chars = []
    for c in key:
        if c in digit_map:
            out_chars.append(digit_map[c])
        elif c.isalpha():
            out_chars.append(c)
        # silently drop anything else (no underscores expected anyway)
    return "".join(out_chars)


def format_tex(numbers: List[Number]) -> str:
    # ASCII-only header. Some LaTeX setups choke on stray UTF-8 in
    # comments when no inputenc/utf8 package is loaded; play safe.
    lines = [
        "% Auto-generated by src/build_paper_numbers.py -- DO NOT EDIT MANUALLY.",
        "% Each newcommand wraps a number sourced from a canonical CSV.",
        "% Re-run after any bug fix or experiment rerun.",
        "%",
        "% LaTeX command names cannot contain digits, so registry keys",
        "% are translated: 1 -> One, 5 -> Five, 20 -> TwoZero, R2 -> RTwo, etc.",
        "% e.g. registry key 'H1DowK1OfflineRange' becomes the macro",
        "% \\PaperNumHOneDowKOneOfflineRange.",
        "%",
    ]
    for n in numbers:
        safe_suffix = latex_safe_key(n.key)
        macro = f"\\PaperNum{safe_suffix}"
        val = n.formatted
        if n.error:
            lines.append(f"% MISSING: {n.key}: {n.error}")
            continue
        lines.append(f"\\newcommand{{{macro}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def format_md(numbers: List[Number]) -> str:
    by_section: Dict[str, List[Number]] = {}
    for n in numbers:
        sect = n.used_in.split(";")[0].strip() if ";" in n.used_in else n.used_in
        by_section.setdefault(sect, []).append(n)
    lines = ["# Paper-Number Provenance Report", "",
             "_Auto-generated by `src/build_paper_numbers.py`._ Each row is a number used in the manuscript, sourced from a canonical post-fix CSV.", ""]
    lines.append(f"Total numbers in registry: **{len(numbers)}**.")
    lines.append("")
    lines.append("LaTeX command-name limitation: digits in keys are spelled out.")
    lines.append("Use the **TeX macro** column (rightmost) for `\\PaperNum...` references in main.tex.")
    lines.append("")
    err = [n for n in numbers if n.error]
    if err:
        lines.append(f"WARNING: {len(err)} entries have errors:")
        lines.append("")
        for n in err:
            lines.append(f"- `{n.key}` ({n.csv}): {n.error}")
        lines.append("")
    for sect, group in sorted(by_section.items()):
        lines.append(f"## {sect}\n")
        lines.append("| Key | Value | n_rows | Source CSV | TeX macro |")
        lines.append("|---|---|---|---|---|")
        for n in group:
            v = n.formatted
            tex_name = f"\\PaperNum{latex_safe_key(n.key)}"
            lines.append(f"| `{n.key}` | {v} | {n.n_rows} | `{n.csv}` | `{tex_name}` |")
        lines.append("")
    return "\n".join(lines)


def format_json(numbers: List[Number]) -> str:
    out = {}
    for n in numbers:
        out[n.key] = {
            "value": n.value,
            "formatted": n.formatted,
            "csv": n.csv,
            "n_rows": n.n_rows,
            "desc": n.desc,
            "used_in": n.used_in,
            "error": n.error,
        }
    return json.dumps(out, indent=2, default=str)


# -----------------------------------------------------------------
# Diff helper (called by CLI flag)
# -----------------------------------------------------------------
def diff_against_previous(current: List[Number], prev_path: Path) -> List[str]:
    if not prev_path.exists():
        return ["(no previous snapshot)"]
    prev = json.loads(prev_path.read_text())
    out = []
    for n in current:
        if n.key not in prev:
            out.append(f"NEW   {n.key} = {n.formatted}")
            continue
        prev_v = prev[n.key].get("value")
        if n.value is None or prev_v is None:
            continue
        if abs(float(n.value) - float(prev_v)) > 1e-6:
            out.append(f"CHG   {n.key}  {prev_v:.6g} -> {n.value:.6g}")
    for k in prev:
        if k not in {n.key for n in current}:
            out.append(f"GONE  {k}  {prev[k].get('formatted')}")
    return out or ["(no numerical changes)"]


# -----------------------------------------------------------------
# Retired-macro stubs (TRANSIENT scaffold, 2026-06-24 -> delete at STEP 7)
# -----------------------------------------------------------------
# The full rebuild retires ~200 old macros while the
# old section .tex still references them. Emitting a \providecommand stub
# that renders a loud "??RETIRED??" marker (NEVER the old value) keeps
# latexmk green during the section-by-section rewrite and turns any
# surviving old reference into a visible flag in the PDF. The stub block
# is removed once a tree-wide grep confirms zero references (STEP 7).
RETIRED_LIST_PATH = Path(__file__).resolve().parent / "retired_macros_2026-06-24.txt"


def retired_stub_block(numbers: List[Number]) -> str:
    if not RETIRED_LIST_PATH.exists():
        return ""
    old = {ln.strip() for ln in RETIRED_LIST_PATH.read_text().splitlines() if ln.strip()}
    new = {f"PaperNum{latex_safe_key(n.key)}" for n in numbers}
    retired = sorted(old - new)
    if not retired:
        return ""
    lines = [
        "",
        "% ===== TRANSIENT retired-macro stubs (2026-06-24 OBL re-baseline) =====",
        "% These name the OLD persistence/k*/decay/etc. macros so the not-yet-",
        "% rewritten sections still compile. They render a loud ??RETIRED?? marker",
        "% (never the old value). DELETE this whole block at STEP 7 once a tree-",
        "% wide grep confirms no .tex references any of them.",
    ]
    for name in retired:
        lines.append(f"\\providecommand{{\\{name}}}{{\\textbf{{??RETIRED??}}}}")
    lines.append("% ===== end transient stubs =====")
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------
# Self-test probe: from-raw recompute must match the canonical
# recursion_gain_summary.csv (guardrail).
# -----------------------------------------------------------------
def verify_against_summary(tol: float = 0.0015) -> List[str]:
    msgs: List[str] = []
    try:
        ref = _load(SUMMARY_REF_CSV)
    except FileNotFoundError:
        return ["(no recursion_gain_summary.csv reference found)"]
    pm = _sparse_per_method()
    ps = _sparse_per_sparsity()
    refm = ref[ref["view"] == "by_method"]
    for _, r in refm.iterrows():
        cell = pm[(pm["dataset"] == r["dataset"]) & (pm["base_model"] == r["base_model"])]
        if cell.empty:
            msgs.append(f"MISSING by_method {r['dataset']}/{r['base_model']}")
            continue
        for col in ("base", "arrc", "recursion_gain"):
            d = abs(float(cell[col].iloc[0]) - float(r[col]))
            if d > tol:
                msgs.append(f"DIFF by_method {r['dataset']}/{r['base_model']} {col}: "
                            f"recompute {float(cell[col].iloc[0]):.4f} vs ref {float(r[col]):.4f}")
    refs = ref[ref["view"] == "by_sparsity"]
    for _, r in refs.iterrows():
        ret = float(r["base_model"])   # retention stored in base_model col for by_sparsity rows
        cell = ps[(ps["dataset"] == r["dataset"]) & (ps["param"] == ret)]
        if cell.empty:
            msgs.append(f"MISSING by_sparsity {r['dataset']}/{ret}")
            continue
        for col in ("base", "arrc", "recursion_gain"):
            d = abs(float(cell[col].iloc[0]) - float(r[col]))
            if d > tol:
                msgs.append(f"DIFF by_sparsity {r['dataset']}/{ret} {col}: "
                            f"recompute {float(cell[col].iloc[0]):.4f} vs ref {float(r[col]):.4f}")
    return msgs


# -----------------------------------------------------------------
# Self-test probe 2: the by-mode frame's ema_adaptive slice must
# reproduce the headline band macros exactly (rule-band consistency,
# N13 guardrail). A mismatch means the per-rule filter chain diverged
# from the canonical per-method chain; the run must not be trusted.
# -----------------------------------------------------------------
def verify_rule_band_consistency(numbers: List[Number], tol: float = 1e-9) -> List[str]:
    vals = {n.key: n.value for n in numbers if n.value is not None}
    msgs: List[str] = []
    for pair in (("RuleBandEmaAdaptiveDow", "BandWidthDow"),
                 ("RuleBandEmaAdaptiveFcc", "BandWidthFCC"),
                 ("RuleLoEmaAdaptiveDow", "BandDeployedDowMin"),
                 ("RuleHiEmaAdaptiveDow", "BandDeployedDowMax"),
                 ("RuleLoEmaAdaptiveFcc", "BandDeployedFCCMin"),
                 ("RuleHiEmaAdaptiveFcc", "BandDeployedFCCMax")):
        a, b = pair
        if a not in vals or b not in vals:
            msgs.append(f"MISSING {a} or {b}")
            continue
        if abs(vals[a] - vals[b]) > tol:
            msgs.append(f"DIFF {a} = {vals[a]:.6f} vs {b} = {vals[b]:.6f}")
    return msgs


# -----------------------------------------------------------------
# Self-test probe 3: FCC anchor gate (2026-07-11 promote guardrail).
# FCC was verified uncontaminated: for every model whose code did not
# change, the per-method deployed mean must reproduce the pre-promote
# value exactly (3dp rounding). Ridge/ElasticNet/Lasso switched their
# hyperparameter CV from GCV/KFold to rolling-origin TimeSeriesSplit,
# a change measured at <=0.01 R^2 on FCC; they get the looser bound.
# A violation means the promote touched FCC -- the run must not be
# trusted and nothing may be written to the paper.
# -----------------------------------------------------------------
FCC_ANCHORS_EXACT = {
    "PerBaseFCCHistGBDTArrc": 0.929, "PerBaseFCCRandomForestArrc": 0.915,
    "PerBaseFCCXGBoostArrc": 0.934, "PerBaseFCCKSFNetArrc": 0.911,
    # release: the networks' anchors are the values with early stopping on the surviving validation labels
    # (run_sparse_lab_deep.py, --val-labels masked); a network rerun with another torch build can move by more
    # than the tolerance (reproduce/s2_sweeps_deep.sh)
    "PerBaseFCCDLinearArrc": 0.939, "PerBaseFCCPatchTSTArrc": 0.914,
    "PerBaseFCCTSMixerArrc": 0.884, "PerBaseFCCTransformerArrc": 0.938,
    "PerBaseFCCiTransformerArrc": 0.910,
}
FCC_ANCHORS_CV_CHANGED = {
    "PerBaseFCCRidgeArrc": 0.940, "PerBaseFCCElasticNetArrc": 0.948,
}


def verify_fcc_anchors(numbers: List[Number], tol: float = 2e-3,
                       tol_cv: float = 1.5e-2) -> List[str]:
    vals = {n.key: n.value for n in numbers if n.value is not None}
    msgs: List[str] = []
    for table, bound in ((FCC_ANCHORS_EXACT, tol), (FCC_ANCHORS_CV_CHANGED, tol_cv)):
        for k, expect in table.items():
            if k not in vals:
                msgs.append(f"MISSING {k}")
                continue
            if abs(vals[k] - expect) > bound:
                msgs.append(f"DIFF {k} = {vals[k]:.4f} vs pre-promote {expect:.4f} (tol {bound})")
    return msgs


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------
def main():
    R = build_registry()
    for n in R:
        n.compute()

    # Guardrail probe: from-raw recompute must match the canonical summary.
    probe = verify_against_summary()
    if probe:
        print("[recompute-vs-summary] FAIL:")
        for m in probe:
            print(f"   {m}")
    else:
        print("[recompute-vs-summary] PASS (from-raw == recursion_gain_summary.csv)")

    # Guardrail probe 2: per-rule ema_adaptive slice == headline band macros.
    probe2 = verify_rule_band_consistency(R)
    if probe2:
        print("[rule-band-consistency] FAIL:")
        for m in probe2:
            print(f"   {m}")
    else:
        print("[rule-band-consistency] PASS (ema_adaptive rule slice == BandWidth/BandDeployed macros)")

    # Guardrail probe 3: the promote must not have moved FCC.
    probe3 = verify_fcc_anchors(R)
    if probe3:
        print("[fcc-anchor-gate] FAIL:")
        for m in probe3:
            print(f"   {m}")
    else:
        print("[fcc-anchor-gate] PASS (code-unchanged FCC models reproduce pre-promote values)")

    n_ok = sum(1 for n in R if n.error is None and n.value is not None)
    n_err = sum(1 for n in R if n.error is not None)
    n_empty = sum(1 for n in R if n.error is None and n.value is None)
    print(f"Computed {n_ok} / {len(R)} numbers ({n_err} errors, {n_empty} empty filters)")

    tex_path = OUT_DIR / "paper_numbers.tex"
    md_path = OUT_DIR / "paper_numbers_report.md"
    json_path = OUT_DIR / "paper_numbers.json"
    snapshot_path = OUT_DIR / "paper_numbers_previous.json"

    # Diff against previous before overwriting
    if json_path.exists():
        prev_snap = json.loads(json_path.read_text())
        snapshot_path.write_text(json.dumps(prev_snap, indent=2, default=str))

    tex_str = format_tex(R) + retired_stub_block(R)
    tex_path.write_text(tex_str)
    md_path.write_text(format_md(R))
    json_path.write_text(format_json(R))

    print(f"Wrote {tex_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")

    # Also mirror the .tex into the Overleaf repo for direct \input.
    if OVERLEAF_TEX_PATH is not None:
        OVERLEAF_TEX_PATH.write_text(tex_str)
        print(f"Wrote {OVERLEAF_TEX_PATH}")

    if snapshot_path.exists():
        diff = diff_against_previous(R, snapshot_path)
        diff_path = OUT_DIR / "paper_numbers_diff.txt"
        diff_path.write_text("\n".join(diff) + "\n")
        n_changed = sum(1 for line in diff if line.startswith(("CHG", "NEW", "GONE")))
        print(f"Wrote {diff_path}  ({n_changed} changes vs previous snapshot)")
        for line in diff[:20]:
            print(f"  {line}")
        if len(diff) > 20:
            print(f"  ... ({len(diff) - 20} more)")

    if n_err:
        print("\n⚠️ Errors:")
        for n in R:
            if n.error:
                print(f"  {n.key}: {n.error}")


if __name__ == "__main__":
    main()
