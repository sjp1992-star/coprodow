"""Data loaders and KIV / path constants.

Loaders and configuration constants for the Dow Chemical impurity
benchmark and the Cao et al. (2025) FCC co-processing benchmark.
Extracted from `ksf_net.py` on the `publish-cep-2026` branch
(2026-05-02) so that data-handling code is locatable without
reading through KSF-Net internals.

Public symbols are re-exported from `ksf_net` for backward
compatibility with the 30+ runner scripts that import them under
the old path.

Public API:
  Constants:
    BUNDLE_ROOT, DOW_DIR, FCC_CSV_CANDIDATES, RESULTS_DIR
    SEED, SAFE_N_JOBS
    DOW_PRIMARY_FLOWS, DOW_PRIMARY_LEVELS, DOW_PRIMARY_PRESSURES,
    DOW_PRIMARY_DPS, DOW_PRIMARY_TEMPS,
    DOW_SECONDARY_COMP, DOW_SECONDARY_FLOWS, DOW_SECONDARY_PRESSURES,
    DOW_SECONDARY_TEMPS, DOW_FEED_COL, DOW_DERIVED,
    DOW_KIVS, FCC_KIVS

  Functions:
    load_dow_data
    prepare_dow_features
    load_fcc_data
    resolve_kiv_indices
    _filter_windowed_kiv_indices
"""
from __future__ import annotations

import os
import warnings
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from dow_events import (DEFAULT_TOL_MULT, legacy_interp_mask,
                        recover_assay_events, verify_roundtrip)

# NOTE: sklearn is imported lazily inside `load_fcc_data` so that the Dow path of
# this module stays import-clean for the torch-first deep runners, which crash on
# macOS if sklearn is imported before torch.  That also lets those runners use the
# canonical loader instead of keeping a hand-rolled copy of it in sync.


# =============================================================================
# Configuration
# =============================================================================
BUNDLE_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = Path(__file__).resolve().parent.parent
# Release: data locations can be set with SOFTSENSOR_DOW_DIR / SOFTSENSOR_FCC_CSV or by
# placing the files as described in data/README.md.  The original bundle layout still works.
DOW_DIR = (Path(os.environ["SOFTSENSOR_DOW_DIR"]) if os.environ.get("SOFTSENSOR_DOW_DIR")
           else BUNDLE_ROOT / "data" / "dow_data"
           if (BUNDLE_ROOT / "data" / "dow_data").is_dir() and not (REPO_ROOT / "data" / "dow_data").is_dir()
           else REPO_ROOT / "data" / "dow_data")
FCC_CSV_CANDIDATES = ([Path(os.environ["SOFTSENSOR_FCC_CSV"])] if os.environ.get("SOFTSENSOR_FCC_CSV") else []) + [
    REPO_ROOT / "cep-fcc-benchmark" / "fcc_normalized_data.csv",
    BUNDLE_ROOT / "soft-sensor-paper" / "cep_benchmark" / "fcc_normalized_data.csv",
    BUNDLE_ROOT / "soft-sensor" / "cep_benchmark" / "fcc_normalized_data.csv",
    BUNDLE_ROOT / "soft-sensor" / "cep-fcc-benchmark" / "fcc_normalized_data.csv",
    BUNDLE_ROOT / "soft-sensor" / "cep-fcc-benchmark" / "fcc_normalized_data.csv.zip",
]
RESULTS_DIR = REPO_ROOT / "results"

SEED = int(os.environ.get("KSF_SEED", "42"))
SAFE_N_JOBS = 1

# Dow variable physical groupings (from Dow Data Challenge documentation)
DOW_PRIMARY_FLOWS = ["x1", "x2", "x3", "x4", "x5", "x6"]
DOW_PRIMARY_LEVELS = ["x7", "x9"]
DOW_PRIMARY_PRESSURES = ["x8", "x14", "x15"]
DOW_PRIMARY_DPS = ["x10", "x11", "x12", "x13"]
DOW_PRIMARY_TEMPS = ["x16", "x17", "x18", "x19", "x20", "x21"]
DOW_SECONDARY_COMP = ["x22", "x35"]
DOW_SECONDARY_FLOWS = ["x23", "x24"]
DOW_SECONDARY_PRESSURES = ["x26", "x27"]
DOW_SECONDARY_TEMPS = ["x28", "x29", "x30", "x31", "x32", "x33", "x34"]
DOW_FEED_COL = ["x36", "x37", "x38", "x39", "x40"]
DOW_DERIVED = [
    "Avg_Reactor_Outlet_Impurity",
    "Avg_Delta_Composition Primary Column",
    "Primary Column Reflux/Feed Ratio",
    "Primary Column Make/Reflux Ratio",
]

# Knowledge-Informed Variables (KIVs) for Dow
# Based on Qin et al. (2021) process knowledge:
#   - Key flows that define column operation: reflux, feed, make, tails
#   - Tails temperatures (x16, x17) - direct quality indicators
#   - Bed temperatures - separation performance indicators
#   - Compositions - direct quality measurements
#   - Derived ratios - key operational ratios
DOW_KIVS = [
    "x1",   # Primary Column Reflux Flow
    "x2",   # Primary Column Tails Flow
    "x5",   # Primary Column Feed Flow from Feed Column
    "x6",   # Primary Column Make Flow
    "x16",  # Primary Column Tails Temperature
    "x17",  # Primary Column Tails Temperature 1
    "x18",  # Primary Column Bed 4 Temperature
    "x22",  # Secondary Column Base Concentration
    "x35",  # Secondary Column Tails Concentration
    "Primary Column Reflux/Feed Ratio",
    "Primary Column Make/Reflux Ratio",
]

# FCC KIVs (based on process flow: Feed -> Riser -> Reactor -> Regenerator -> Products)
FCC_KIVS = [
    "Feature_01",  # Fossil feed flow - primary input
    "Feature_02",  # Bio-feed flow - key co-processing variable
    "Feature_06",  # Catalyst circulation rate - controls conversion
    "Feature_09",  # Riser temperature - cracking severity
    "Feature_13",  # Catalyst-to-oil ratio - key operational parameter
    "Feature_14",  # Reactor temperature - reaction conditions
    "Feature_15",  # Conversion rate - direct performance indicator
]


# =============================================================================
# Module 0: Data Loading & Preprocessing
# =============================================================================
#: metadata columns added by the loader; never features, never targets
DOW_META_COLS = ["_assay_time_h", "_assay_kind", "_grid_time_h"]


def _dow_hours(ts: pd.Series) -> np.ndarray:
    """Hours since the first row.  The training file writes midnight as
    ``0:00:00 AM`` and 1 pm as ``1:00:00 PM``, which neither ``%H %p`` (drops the
    PM) nor ``%I %p`` (rejects hour 0) parses correctly, so the general parser is
    used and the result is checked."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(ts)
    if dt.isna().any() or not dt.is_monotonic_increasing or dt.duplicated().any():
        raise ValueError("Dow timestamps are missing, duplicated, or out of order")
    return (dt - dt.iloc[0]).dt.total_seconds().values / 3600.0


def load_dow_data(
    use_outlier_removed: bool = True,
    remove_interpolated_y: bool = True,
    remove_y_spikes: bool = True,
    *,
    tol_mult: float = DEFAULT_TOL_MULT,
    collapse_straddle: bool = True,
    identification: str = "certified",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Dow training and validation data on the full hourly grid.

    The released ``y:Impurity`` column is a linear interpolation of irregular
    laboratory assays onto the hourly process grid (Qin et al. 2021, p.14).  With
    ``remove_interpolated_y=True`` the assays are recovered by inverting that
    interpolation (see ``dow_events``), and ``y:Impurity`` is set to the recovered
    assay value on the ~1.5% of rows where an assay actually landed and to NaN
    everywhere else.

    THE FRAMES RETURNED SPAN THE WHOLE HOURLY GRID.  Process variables ``x`` are
    available every hour and lag features must be built on that grid, which is
    what ``prepare_dow_features`` does before it selects the assay rows.  Reading
    ``y:Impurity`` straight off these frames therefore yields mostly NaN, on
    purpose: the interpolated rows carry no measurement.

    Parameters:
        use_outlier_removed: Use the pre-cleaned training file.
        remove_interpolated_y: Recover the assays and mask the interpolated rows.
            When False the published (interpolated) column is returned untouched,
            which is what the Qin "with interpolated data" comparison needs.
        remove_y_spikes: Drop recovered validation assays above the training
            maximum.  The validation file contains two interpolation ramps whose
            apexes read 17.2 and 34.0, impossible against a training max of 8.8.
        tol_mult: headroom on the formatting bound used by the recovery; 1.0 is
            the exact bound.  Exposed for the sensitivity analysis only.
        collapse_straddle: merge the two grid rows flanking an off-grid assay
            into the single assay that produced them.  Leaving this on is what
            stops one assay from being counted as two hour-apart measurements.

    Returns:
        (train_df, val_df), full hourly grid, with ``timestamp``, the 44 ``x``
        columns, ``y:Impurity`` (assay value or NaN), and the ``DOW_META_COLS``.
        Recovery statistics are attached to ``df.attrs["dow_events"]``.
    """
    if use_outlier_removed:
        train_path = DOW_DIR / "ImpurityDataSet_Training_OutliersRemoved_fixed.csv"
        if train_path.exists():
            train_df = pd.read_csv(train_path)
        else:
            # release: the loader reads only the two CSV files, which tools/dow_xlsx_to_csv.py rebuilds byte for
            # byte from the organisers' workbooks; pandas.read_excel cannot open the training workbook (its cell
            # references are bare row numbers), so the former fallback to it always failed
            raise FileNotFoundError(f"{train_path} not found; run python tools/dow_xlsx_to_csv.py "
                                    "<folder with the organisers' workbooks>  (see data/README.md)")
    else:
        train_df = pd.read_excel(DOW_DIR / "ImpurityDataset_Traning.xlsx")

    val_csv = DOW_DIR / "ImpurityDataset_Validation.csv"
    if val_csv.exists():
        val_df = pd.read_csv(val_csv)
    else:
        # release: one input path only, the CSV checked by tools/dow_xlsx_to_csv.py (see above)
        raise FileNotFoundError(f"{val_csv} not found; run python tools/dow_xlsx_to_csv.py "
                                "<folder with the organisers' workbooks>  (see data/README.md)")

    # Standardize column names
    for df in [train_df, val_df]:
        date_cols = [c for c in df.columns if "date" in c.lower() or "id" in c.lower() or "primary id" in c.lower()]
        if date_cols:
            df.rename(columns={date_cols[0]: "timestamp"}, inplace=True)
        for col in df.columns:
            if col not in ["timestamp"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    target_col = "y:Impurity"
    if not remove_interpolated_y:
        for df in [train_df, val_df]:
            df["_assay_time_h"] = _dow_hours(df["timestamp"])
            df["_assay_kind"] = "published"
        if remove_y_spikes:
            spike = val_df[target_col] > train_df[target_col].max()
            val_df = val_df[~spike].reset_index(drop=True)
        return train_df, val_df

    if identification == "legacy":
        # BRIDGE PROTOCOL (2026-07-12, comparison only): identify
        # "real measurements" with the legacy |d2y|<1e-10 pointwise detector
        # instead of the certified reconstruction. This reproduces the
        # literature-style identification (rounding-blind, keeps straddle
        # neighbours and most interpolated rows) on the FIXED modelling code,
        # so the two identifications can be compared like-for-like. Never use
        # for headline results; the certified path is canonical.
        out = []
        for df, name in [(train_df, "dow.train"), (val_df, "dow.val")]:
            t = _dow_hours(df["timestamp"])
            y = df[target_col].to_numpy(dtype=float)
            surv = (~legacy_interp_mask(y)) & np.isfinite(y)
            df = df.copy()
            df[target_col] = np.where(surv, y, np.nan)
            df["_assay_time_h"] = np.where(surv, t, np.nan)
            df["_assay_kind"] = np.where(surv, "legacy", "interpolated")
            df.attrs["dow_events"] = {
                "n_rows": float(len(df)), "n_assays": float(surv.sum()),
                "n_interp_rows": float((~surv).sum()),
                "identification": "legacy",
            }
            out.append(df)
        train_df, val_df = out
    elif identification != "certified":
        raise ValueError(f"unknown identification: {identification!r}")

    # The training file was stored as float32 at some point in its history; the
    # validation file was not.  ``recover_assay_events`` asserts both.
    if identification == "certified":
        out = []
        for df, float32, name in [(train_df, True, "dow.train"), (val_df, False, "dow.val")]:
            t = _dow_hours(df["timestamp"])
            y = df[target_col].to_numpy(dtype=float)
            ev = recover_assay_events(t, y, float32=float32, tol_mult=tol_mult,
                                      collapse_straddle=collapse_straddle, name=name)
            rt = verify_roundtrip(t, y, ev, float32=float32)
            assay = ev.is_assay
            y_new = np.full(len(df), np.nan)
            kind = np.full(len(df), "interpolated", dtype=object)
            y_new[ev.row[assay]] = ev.value[assay]
            kind[ev.row[assay]] = ev.kind[assay]
            t_new = np.full(len(df), np.nan)
            t_new[ev.row[assay]] = ev.t[assay]
            df = df.copy()
            df[target_col] = y_new
            df["_assay_time_h"] = t_new
            df["_assay_kind"] = kind
            stats = dict(ev.stats)
            stats.update({f"roundtrip_{k}": v for k, v in rt.items()})
            df.attrs["dow_events"] = stats
            out.append(df)
        train_df, val_df = out

    if remove_y_spikes:
        # The apex of an interpolation ramp is recovered as an "assay"; two such
        # apexes (17.2, 34.0) exist in validation and are physically impossible.
        train_max = float(np.nanmax(train_df[target_col].to_numpy(dtype=float)))
        spike = val_df[target_col].to_numpy(dtype=float) > train_max
        n_spike = int(np.nansum(spike))
        val_df.loc[spike, target_col] = np.nan
        val_df.loc[spike, "_assay_kind"] = "spike"
        val_df.attrs["dow_events"]["n_spike_assays_removed"] = float(n_spike)

    return train_df, val_df


def _add_dow_lags(df: pd.DataFrame, cols: List[str], n_lags: int):
    """Lag the process variables on the HOURLY GRID, not on surviving rows.

    ``df`` spans the full hourly grid, so ``shift(lag)`` is a true lag of ``lag``
    hours -- except across the gaps left by outlier removal and the four-month
    production break, where the shifted row is older than it claims to be.  Those
    lag values are set to NaN and the affected rows drop out.  (The old loader
    shifted over the rows that survived interpolation removal, so ``x_lag1``
    silently meant "the previous surviving row", hours or days earlier.)
    """
    t = df["_grid_time_h"].to_numpy(dtype=float)
    frames = [df[cols]]
    names = list(cols)
    for lag in range(1, n_lags + 1):
        shifted = df[cols].shift(lag)
        stale = np.abs(np.r_[np.full(lag, np.nan), t[lag:] - t[:-lag]] - lag) > 1e-6
        shifted.loc[stale, :] = np.nan
        shifted.columns = [f"{c}_lag{lag}" for c in cols]
        frames.append(shifted)
        names.extend(shifted.columns.tolist())
    return pd.concat(frames, axis=1), names


def prepare_dow_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_lags: int = 5,
    *,
    return_times: bool = False,
):
    """Prepare Dow features with lag augmentation, then select the assay rows.

    ``train_df`` / ``val_df`` come from ``load_dow_data`` and span the full hourly
    grid.  Lags are built on that grid; the returned rows are the recovered
    laboratory assays, whose ``x`` is taken from the last hourly observation at or
    before the sampling instant.

    Returns:
        X_train, X_val, y_train, y_val, feature_names
        (+ t_train, t_val assay times in hours, when ``return_times``)
    """
    target_col = "y:Impurity"
    drop_cols = ["timestamp", target_col] + DOW_META_COLS

    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    outs = []
    for df in (train_df, val_df):
        df = df.copy()
        df["_grid_time_h"] = _dow_hours(df["timestamp"])
        if n_lags > 0:
            X_df, feat_names = _add_dow_lags(df, feature_cols, n_lags)
        else:
            X_df, feat_names = df[feature_cols], list(feature_cols)
        y = df[target_col].to_numpy(dtype=float)
        t = df["_assay_time_h"].to_numpy(dtype=float)
        keep = np.isfinite(y) & X_df.notna().all(axis=1).to_numpy()
        outs.append((X_df.loc[keep].to_numpy(dtype=np.float64), y[keep], t[keep]))

    (X_train, y_train, t_train), (X_val, y_val, t_val) = outs

    # `keep` already excludes every row with a missing feature, so this is a no-op;
    # it is retained as a guard for callers that assemble the frames differently.
    med = np.nanmedian(X_train, axis=0)
    X_train = np.where(np.isnan(X_train), med, X_train)
    X_val = np.where(np.isnan(X_val), med, X_val)

    if return_times:
        return X_train, X_val, y_train, y_val, feat_names, t_train, t_val
    return X_train, X_val, y_train, y_val, feat_names


def load_fcc_data(
    window_size: int = 10,
    split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load FCC data with sliding window and strict time split.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names
    """
    from sklearn.preprocessing import StandardScaler

    fcc_path = None
    for p in FCC_CSV_CANDIDATES:
        if p.exists():
            fcc_path = p
            break
    if fcc_path is None:
        tried = "\n".join(str(p) for p in FCC_CSV_CANDIDATES)
        raise FileNotFoundError(f"FCC data file not found. Tried:\n{tried}")

    if fcc_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(fcc_path, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX/")]
            if not csv_members:
                raise ValueError(f"No CSV file found in ZIP: {fcc_path}")
            with zf.open(csv_members[0], "r") as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(fcc_path)

    target_col = "Target"
    feature_cols = [c for c in df.columns if c != target_col]

    X_raw = df[feature_cols].values
    y_raw = df[target_col].values

    # Create sliding window sequences
    n_samples = len(X_raw) - window_size + 1
    n_features = X_raw.shape[1]

    X_seq = np.zeros((n_samples, window_size * n_features))
    y_seq = y_raw[window_size - 1:]

    for i in range(n_samples):
        X_seq[i] = X_raw[i:i + window_size].flatten()

    # Time-forward split
    n_total = len(X_seq)
    n_train = int(n_total * split_ratio[0])
    n_val = int(n_total * split_ratio[1])

    X_train = X_seq[:n_train]
    X_val = X_seq[n_train:n_train + n_val]
    X_test = X_seq[n_train + n_val:]
    y_train = y_seq[:n_train]
    y_val = y_seq[n_train:n_train + n_val]
    y_test = y_seq[n_train + n_val:]

    # Strict scaler: fit on train only
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val = scaler_y.transform(y_val.reshape(-1, 1)).ravel()
    y_test = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Feature names for windowed data
    feat_names = []
    for t in range(window_size):
        for col in feature_cols:
            feat_names.append(f"{col}_t-{window_size - 1 - t}")

    return X_train, X_val, X_test, y_train, y_val, y_test, feat_names


def resolve_kiv_indices(kiv_names: List[str], feature_names: List[str]) -> List[int]:
    """Map KIV variable names to indices in the feature array."""
    indices = []
    for name in kiv_names:
        name_norm = name.strip()
        for i, fn in enumerate(feature_names):
            fn_norm = fn.strip()
            # base token before ":" (Dow columns look like "x1:Primary Column Reflux Flow")
            fn_base = fn_norm.split(":", 1)[0].strip()
            # remove lag suffix to compare base names
            fn_base_no_lag = fn_base.split("_lag", 1)[0]
            fn_no_lag = fn_norm.split("_lag", 1)[0]

            if (
                fn_norm == name_norm
                or fn_no_lag == name_norm
                or fn_base == name_norm
                or fn_base_no_lag == name_norm
                or fn_norm.startswith(f"{name_norm}:")
                or fn_norm.startswith(f"{name_norm}_")
                or fn_norm.startswith(f"{name_norm}_lag")
            ):
                indices.append(i)
    return sorted(set(indices))


def _filter_windowed_kiv_indices(
    indices: List[int],
    feature_names: List[str],
    keep_recent_steps: Optional[int] = None,
) -> List[int]:
    """Keep only recent windowed KIVs (e.g., t-0..t-(k-1)) for FCC."""
    if keep_recent_steps is None:
        return sorted(set(indices))
    k = max(1, int(keep_recent_steps))
    out = []
    for i in indices:
        fn = feature_names[i].strip()
        if "_t-" in fn:
            try:
                lag = int(fn.rsplit("_t-", 1)[1])
                if lag <= (k - 1):
                    out.append(i)
            except ValueError:
                out.append(i)
        else:
            out.append(i)
    return sorted(set(out))


__all__ = [
    "BUNDLE_ROOT",
    "DOW_DIR",
    "FCC_CSV_CANDIDATES",
    "RESULTS_DIR",
    "SEED",
    "SAFE_N_JOBS",
    "DOW_PRIMARY_FLOWS",
    "DOW_PRIMARY_LEVELS",
    "DOW_PRIMARY_PRESSURES",
    "DOW_PRIMARY_DPS",
    "DOW_PRIMARY_TEMPS",
    "DOW_SECONDARY_COMP",
    "DOW_SECONDARY_FLOWS",
    "DOW_SECONDARY_PRESSURES",
    "DOW_SECONDARY_TEMPS",
    "DOW_FEED_COL",
    "DOW_DERIVED",
    "DOW_KIVS",
    "FCC_KIVS",
    "DOW_META_COLS",
    "load_dow_data",
    "prepare_dow_features",
    "load_fcc_data",
    "resolve_kiv_indices",
    "_filter_windowed_kiv_indices",
]
