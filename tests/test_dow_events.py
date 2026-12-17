"""Assay-event recovery for the Dow impurity column (bug fixed 2026-07-10).

Every check here is paired with a probe that feeds the checker a known-bad input
and asserts it fails.  A verifier that has never been seen to fire is not a
verifier.

Reference: src/dow_events.py; the bug it replaces lived at data_loaders.py:184.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import dow_events as de  # noqa: E402


# ---------------------------------------------------------------------------
# helpers: build a column exactly the way Dow did
# ---------------------------------------------------------------------------
def _round6(y):
    return de._round_sigfigs(np.asarray(y, dtype=float))


def _make_column(assay_t, assay_y, n_hours, float32=False):
    """Interpolate assays onto an hourly grid and format to 6 significant figures."""
    t = np.arange(n_hours, dtype=float)
    y = np.interp(t, assay_t, assay_y)
    if float32:
        y = np.float32(y).astype(float)
    return t, _round6(y)


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(7)
    at = np.cumsum(rng.uniform(3.0, 9.0, size=60)) + 0.37     # off-grid, irregular
    ay = 3.0 + np.cumsum(rng.normal(0, 0.35, size=60))
    ay = np.clip(ay, 0.2, 8.0)
    n = int(np.floor(at[-1])) + 1
    t, y = _make_column(at, ay, n)
    inside = (at > t[0]) & (at < t[-1])
    return t, y, at[inside], ay[inside]


# ---------------------------------------------------------------------------
# 1. quantisation model
# ---------------------------------------------------------------------------
def test_quantum_is_value_dependent():
    q = de.quantum(np.array([0.5, 1.0, 9.99999, 10.0, 33.9648]))
    assert np.allclose(q, [1e-6, 1e-5, 1e-5, 1e-4, 1e-4])


def test_assert_quantization_accepts_and_rejects():
    good = _round6(np.array([1.234567, 4.999999, 12.34567]))
    de.assert_quantization(good, name="good")                       # must not raise
    bad = good + 3e-7                                               # PROBE: off the grid
    with pytest.raises(ValueError, match="significant-figure grid"):
        de.assert_quantization(bad, name="bad")


def test_float32_slack_is_necessary_and_sufficient():
    y = _round6(np.linspace(1.0, 8.0, 500))
    y32 = np.float32(y).astype(float)                               # what the train file did
    with pytest.raises(ValueError):                                 # PROBE: no slack -> reject
        de.assert_quantization(y32, float32=False)
    de.assert_quantization(y32, float32=True)                       # with slack -> accept


# ---------------------------------------------------------------------------
# 2. the bug itself
# ---------------------------------------------------------------------------
def test_legacy_detector_misses_most_interpolated_rows(synthetic):
    """data_loaders.py:184 kept ~60% of the interpolation artefacts."""
    t, y, at, _ = synthetic
    legacy = de.legacy_interp_mask(y)
    truth = de.recover_assay_events(t, y).interp_mask
    assert truth.mean() > 0.85, "synthetic column should be mostly interpolation"
    survivors = ~legacy
    kept_artefacts = (survivors & truth).sum()
    assert kept_artefacts / survivors.sum() > 0.4, (
        "the legacy detector is supposed to leak interpolation artefacts; if this "
        "fails the regression guard has lost its meaning"
    )


def test_legacy_detector_inflates_persistence(synthetic):
    """The leaked artefacts sit one hour apart on a straight line, so copying the
    previous value looks near-perfect.  That is the whole 0.93-vs-0.72 story."""
    def pers(v):
        return 1 - np.sum((v[1:] - v[:-1]) ** 2) / np.sum((v[1:] - v[1:].mean()) ** 2)

    t, y, at, ay = synthetic
    legacy_r2 = pers(y[~de.legacy_interp_mask(y)])
    ev = de.recover_assay_events(t, y)
    true_r2 = pers(ev.value[ev.is_assay])
    assert legacy_r2 > true_r2 + 0.1


# ---------------------------------------------------------------------------
# 3. recovery is exact
# ---------------------------------------------------------------------------
def test_recovers_planted_assays(synthetic):
    t, y, at, ay = synthetic
    ev = de.recover_assay_events(t, y)
    got = ev.t[ev.kind != "boundary"]
    assert len(got) == len(at), f"recovered {len(got)} assays, planted {len(at)}"
    err_h = np.abs(np.sort(got) - np.sort(at))
    # the vertex time is estimated from values rounded to six significant figures,
    # so it is good to seconds -- irrelevant against a multi-hour assay cadence
    assert err_h.max() < 0.02, f"worst assay time off by {err_h.max()*3600:.0f} s"
    assert np.median(err_h) < 1e-3
    assert np.max(np.abs(ev.value[ev.kind != "boundary"] - ay)) < 1e-3


def test_certificate_proves_the_model(synthetic):
    t, y, _, _ = synthetic
    ev = de.recover_assay_events(t, y)
    assert ev.stats["n_pieces_uncertified"] == 0
    assert ev.stats["certificate_s"] <= 1e-9


def test_certificate_fails_when_pieces_are_forced_to_merge(synthetic):
    """PROBE: a segmentation that misses true vertices must not certify."""
    t, y, _, _ = synthetic
    ev = de.recover_assay_events(t, y, tol_mult=1e6, check_quantization=False)
    assert ev.stats["n_pieces"] < 5
    assert ev.stats["certificate_s"] > 1e-9


def test_roundtrip_reproduces_the_published_column(synthetic):
    t, y, _, _ = synthetic
    ev = de.recover_assay_events(t, y)
    rt = de.verify_roundtrip(t, y, ev)
    assert rt["within_2q_frac"] == 1.0
    assert rt["max_abs_error"] < 1e-4


def test_planted_vertex_inside_a_long_segment_is_found():
    """PROBE (positive): a real assay hidden mid-segment must reappear."""
    t, y = _make_column([0.0, 40.0], [2.0, 3.0], 41)                # one long line
    assert de.recover_assay_events(t, y).stats["n_assays"] == 0     # no interior vertex
    t, y = _make_column([0.0, 20.0, 40.0], [2.0, 2.4, 3.0], 41)     # kink of 0.1 in slope
    ev = de.recover_assay_events(t, y)
    assert ev.stats["n_assays"] == 1
    assert abs(ev.t[ev.is_assay][0] - 20.0) < 1e-6


def test_curvature_is_not_mistaken_for_a_line():
    """PROBE (negative): a quadratic must not certify as one linear piece."""
    t = np.arange(41, dtype=float)
    w = t / 40.0
    y = _round6(2.0 + w + 0.02 * w * (1 - w))                       # gentle bulge
    ev = de.recover_assay_events(t, y)
    assert ev.stats["n_pieces"] > 1
    assert ev.stats["n_pieces_uncertified"] == 0


def test_non_interpolated_signal_gives_one_piece_per_row():
    """Negative control: the algorithm must not find structure that is not there."""
    rng = np.random.default_rng(3)
    t = np.arange(2000, dtype=float)
    y = _round6(3.0 + np.cumsum(rng.normal(0, 0.05, 2000)))
    ev = de.recover_assay_events(t, y, certify=False)
    assert ev.stats["n_pieces"] / ev.stats["n_rows"] > 0.9


# ---------------------------------------------------------------------------
# 4. straddle pairs -- the residual form of the bug
# ---------------------------------------------------------------------------
def test_off_grid_assay_is_one_event_not_two():
    t, y = _make_column([0.0, 10.5, 21.0], [2.0, 4.0, 1.0], 22)
    ev = de.recover_assay_events(t, y)
    assays = ev.kind[ev.is_assay]
    assert list(assays) == ["straddle"]
    assert abs(ev.t[ev.is_assay][0] - 10.5) < 1e-4
    assert abs(ev.value[ev.is_assay][0] - 4.0) < 1e-4
    # both flanking rows carry interpolated values
    assert ev.interp_mask[10] and ev.interp_mask[11]


def test_not_collapsing_straddles_double_counts():
    """PROBE: leaving the chord in place is exactly what a pointwise detector does."""
    t, y = _make_column([0.0, 10.5, 21.0], [2.0, 4.0, 1.0], 22)
    ev = de.recover_assay_events(t, y, collapse_straddle=False, certify=False)
    assert ev.stats["n_assays"] == 2
    gaps = np.diff(ev.t[ev.is_assay])
    assert np.isclose(gaps[0], 1.0), "the two halves of one assay sit one hour apart"


def test_spike_apex_is_not_collapsed():
    """A chord whose slope lies outside the two neighbouring slopes is a real,
    steep segment (the apex of an interpolation ramp), not a straddle."""
    t, y = _make_column([0.0, 12.0, 12.9, 30.0], [4.0, 34.0, 4.0, 3.6], 31)
    ev = de.recover_assay_events(t, y, certify=False)
    peak = ev.value[ev.is_assay].max()
    assert peak > 30.0, "the apex must survive as its own event so it can be filtered"


def test_parallel_but_offset_lines_are_not_a_straddle():
    """PROBE: a discontinuity has two vertices, not one.  Collapsing it moved a
    validation assay by 0.15 before this guard existed."""
    t = np.arange(40, dtype=float)
    y = np.where(t < 20, 4.8 - 0.0085 * t, 4.5 - 0.0085 * t)        # 0.3 jump, same slope
    y = _round6(y)
    ev = de.recover_assay_events(t, y, certify=False)
    rec = de.reconstruct_from_events(t, ev)
    assert np.nanmax(np.abs(rec - y)) < 1e-4


# ---------------------------------------------------------------------------
# 5. the real files
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dow_frames():
    from data_loaders import load_dow_data
    return load_dow_data()


def test_real_dow_certificate_and_cadence(dow_frames):
    train_df, val_df = dow_frames
    for name, df, lo, hi in [("train", train_df, 3.0, 5.0), ("val", val_df, 2.5, 4.5)]:
        s = df.attrs["dow_events"]
        assert s["n_pieces_uncertified"] == 0, f"{name}: uncertified pieces"
        assert s["certificate_s"] <= 1e-9, f"{name}: certificate not proven"
        assert s["roundtrip_within_2q_frac"] > 0.999, f"{name}: round-trip drifted"
        assert s["roundtrip_max_abs_error"] < 1e-3, f"{name}: round-trip outlier"
        t = df["_assay_time_h"].to_numpy(dtype=float)
        t = t[np.isfinite(t)]
        per_day = len(t) / ((t[-1] - t[0]) / 24.0)
        assert lo < per_day < hi, f"{name}: {per_day:.2f} assays/day is outside 'several a day'"


def test_real_dow_interpolated_rows_are_masked(dow_frames):
    train_df, val_df = dow_frames
    for df in (train_df, val_df):
        y = df["y:Impurity"].to_numpy(dtype=float)
        assert np.isfinite(y).mean() < 0.20, "most rows must be interpolation, hence NaN"
        assert np.all(np.isfinite(y) == (df["_assay_kind"] != "interpolated").to_numpy()
                      & (df["_assay_kind"] != "spike").to_numpy())


def test_real_dow_spike_apexes_removed(dow_frames):
    train_df, val_df = dow_frames
    assert val_df.attrs["dow_events"]["n_spike_assays_removed"] == 2
    ymax = np.nanmax(val_df["y:Impurity"].to_numpy(dtype=float))
    assert ymax <= np.nanmax(train_df["y:Impurity"].to_numpy(dtype=float))


def test_lags_are_true_hourly_lags(dow_frames):
    """The old loader lagged over surviving rows, so `x_lag1` could be days old."""
    from data_loaders import _dow_hours, prepare_dow_features
    train_df, val_df = dow_frames
    X, _, _, _, names, t_tr, _ = prepare_dow_features(train_df, val_df, n_lags=1,
                                                      return_times=True)
    col = "x1:Primary Column Reflux Flow"
    i0, i1 = names.index(col), names.index(f"{col}_lag1")
    grid = train_df[col].to_numpy(dtype=float)
    grid_t = _dow_hours(train_df["timestamp"])
    rows = np.searchsorted(grid_t, t_tr + 1e-6, side="right") - 1
    assert np.allclose(X[:, i0], grid[rows])                      # x at the sample row
    assert np.allclose(X[:, i1], grid[rows - 1])                  # x one HOUR earlier
    assert np.allclose(grid_t[rows] - grid_t[rows - 1], 1.0)      # ... and it really is


def test_no_assay_pairs_closer_than_one_hour(dow_frames):
    """Straddle collapse must remove the spurious 1-hour feedback cadence.

    A handful of genuinely adjacent assays survive (the apex of an interpolation
    ramp, a step change); what must not survive is the 72-84% of one-hour gaps the
    legacy detector produced by keeping both halves of every off-grid assay.
    """
    for df in dow_frames:
        t = np.sort(df["_assay_time_h"].to_numpy(dtype=float))
        t = t[np.isfinite(t)]
        gaps = np.diff(t)
        assert gaps.min() >= 1.0 - 1e-9
        assert np.mean(np.abs(gaps - 1.0) < 1e-6) < 0.03
        assert np.median(gaps) > 4.0, "assay cadence should be several hours"


def test_loader_legacy_identification_fingerprint():
    """The bridge protocol (identification="legacy") must reproduce the legacy
    detector's fingerprint on the validation file: ~3502 survivor rows, ~72%
    of them one hour apart -- the artificially fresh cadence the certified
    reconstruction removes. Guards the bridge (comparison-only) option
    against silently drifting onto the certified path."""
    from data_loaders import load_dow_data
    tr, va = load_dow_data(identification="legacy", remove_y_spikes=False)
    assert va.attrs["dow_events"]["identification"] == "legacy"
    n_surv = int(va["_assay_time_h"].notna().sum())
    assert 3400 <= n_surv <= 3600, n_surv          # 3502 expected
    t = np.sort(va["_assay_time_h"].dropna().to_numpy(dtype=float))
    one_hr = float(np.mean(np.abs(np.diff(t) - 1.0) < 1e-6))
    assert 0.6 <= one_hr <= 0.85, one_hr            # ~0.716 expected
    # certified path must be unaffected by the new parameter's default
    tr2, va2 = load_dow_data()
    assert int(va2["_assay_time_h"].notna().sum()) == 756
