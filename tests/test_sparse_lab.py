"""Probe-backed tests for the FCC sparse-laboratory feedback simulation.

The load-bearing probe is `test_apply_scheduled_matches_uniform`: the new
`RecursiveResidualCorrector.apply_scheduled` must reproduce the existing
`apply(feedback_delay=k)` EXACTLY when the feedback schedule is uniform
(feedback_index = arange(n) - k). If that equivalence holds, the sparse /
irregular schedule path reuses the exact, bug-audited correction math.

`test_apply_scheduled_probe_wrong_index_differs` keeps that equivalence
test non-vacuous: a deliberately wrong feedback index must change the
output for feedback-using modes.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arrc import RecursiveResidualCorrector  # noqa: E402
import sparse_lab as sl  # noqa: E402

MODES = ["ar1", "ar1_huber", "naive", "ema", "ema_adaptive", "mean_bias", "qin_obl"]


def _ar1_residuals(n, phi=0.8, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, n)
    r = np.empty(n)
    r[0] = 0.5
    for t in range(1, n):
        r[t] = 0.5 * (1 - phi) + phi * r[t - 1] + e[t]
    return r


def _fit_corrector(mode, seed=0):
    rng = np.random.default_rng(seed)
    n = 400
    y_base = np.cumsum(rng.normal(0, 1, n)) * 0.1
    y_true = y_base + _ar1_residuals(n, phi=0.8, seed=seed + 1)
    c = RecursiveResidualCorrector(mode=mode)
    c.fit(y_true, y_base)
    return c


def _eval_series(n=300, seed=1):
    rng = np.random.default_rng(seed)
    y_base = np.cumsum(rng.normal(0, 1, n)) * 0.1
    y_obs = y_base + _ar1_residuals(n, phi=0.8, seed=seed + 5)
    return y_base, y_obs


# --- load-bearing equivalence probe -----------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_apply_scheduled_matches_uniform(mode):
    c = _fit_corrector(mode)
    y_base, y_obs = _eval_series()
    n = len(y_base)
    for k in (1, 3, 5, 8):
        ref = c.apply(y_base, y_obs, feedback_delay=k)
        got = c.apply_scheduled(y_base, y_obs, np.arange(n) - k)
        assert np.allclose(ref, got, atol=1e-9), f"{mode} k={k} mismatch"


def test_apply_scheduled_probe_wrong_index_differs():
    # Guard against a vacuous equivalence test: a wrong feedback index must
    # change the output for feedback-using modes.
    y_base, y_obs = _eval_series(seed=2)
    n = len(y_base)
    for mode in ("naive", "ema", "ar1"):
        c = _fit_corrector(mode, seed=3)
        ref = c.apply(y_base, y_obs, feedback_delay=5)
        wrong = c.apply_scheduled(y_base, y_obs, np.arange(n) - 6)
        assert not np.allclose(ref, wrong, atol=1e-6), f"{mode} wrong index unexpectedly matched"


# --- schedule generation: TIME-only, reproducible ---------------------------
def test_regular_schedule_counts_and_time_only():
    n = 1000
    for L in (6, 12, 24, 48):
        m = sl.make_lab_schedule(n, L, "regular")
        assert m.sum() == len(range(0, n, L))
        assert np.array_equal(m, sl.make_lab_schedule(n, L, "regular"))  # deterministic


def test_jittered_and_dow_seeded_reproducible():
    n = 2000
    a = sl.make_lab_schedule(n, 12, "jittered", seed=42, jitter_frac=0.5)
    assert np.array_equal(a, sl.make_lab_schedule(n, 12, "jittered", seed=42, jitter_frac=0.5))
    assert not np.array_equal(a, sl.make_lab_schedule(n, 12, "jittered", seed=7, jitter_frac=0.5))
    dow = np.array([1, 1, 1, 2, 2, 3, 6, 12])
    d = sl.make_lab_schedule(n, 0, "dow_matched", seed=1, dow_intervals=dow)
    assert d.sum() > 0
    assert np.array_equal(d, sl.make_lab_schedule(n, 0, "dow_matched", seed=1, dow_intervals=dow))


def test_random_uniform_retention_seeded_and_time_only():
    n = 40000
    # expected retention ~= p, seeded-reproducible, seed-sensitive
    for pct in (0.50, 0.10, 0.02):
        a = sl.make_lab_schedule(n, 0, "random_uniform", seed=42, p=pct)
        assert np.array_equal(a, sl.make_lab_schedule(n, 0, "random_uniform", seed=42, p=pct))
        assert not np.array_equal(a, sl.make_lab_schedule(n, 0, "random_uniform", seed=7, p=pct))
        assert abs(a.mean() - pct) < 0.01, f"retention {a.mean():.4f} != p={pct}"
    # p defaults to 1/L when not given
    b = sl.make_lab_schedule(n, 10, "random_uniform", seed=3)
    assert abs(b.mean() - 0.1) < 0.01
    # the Bernoulli mask stays causal under returned_source_index (no leakage)
    m = sl.make_lab_schedule(2000, 0, "random_uniform", seed=5, p=0.1)
    t_axis = np.arange(2000)
    for D in (0, 6):
        src = sl.returned_source_index(m, D, 2000)
        ok = (src == -1) | ((src >= 0) & (src + D <= t_axis) & m[np.clip(src, 0, None)])
        assert ok.all() and np.all(np.diff(src) >= 0)


# --- causality / no future leakage ------------------------------------------
def test_returned_source_is_causal_and_monotone():
    n = 500
    m = sl.make_lab_schedule(n, 12, "regular")
    t_axis = np.arange(n)
    for D in (0, 6, 36):
        src = sl.returned_source_index(m, D, n)
        ok = (src == -1) | ((src >= 0) & (src + D <= t_axis) & m[np.clip(src, 0, None)])
        assert ok.all(), f"D={D}: future or non-lab feedback leaked"
        assert np.all(np.diff(src) >= 0), f"D={D}: source index not monotone in t"


def test_persistence_reduces_to_lagD_when_dense():
    n = 200
    m = np.ones(n, dtype=bool)
    y = np.cumsum(np.random.default_rng(0).normal(0, 1, n))
    for D in (1, 5, 12):
        p = sl.sparse_persistence(y, m, D, prior_lab_value=y[0])
        assert np.allclose(p[D:], y[:-D], atol=1e-9), f"D={D}"


def test_sparse_arrc_uses_only_returned_labels():
    # Corrupting y at all non-returned positions must not change the result.
    rng = np.random.default_rng(3)
    n = 300
    y_base = np.cumsum(rng.normal(0, 1, n)) * 0.1
    y = y_base + _ar1_residuals(n, seed=9)
    c = _fit_corrector("ar1", seed=4)
    m = sl.make_lab_schedule(n, 12, "regular")
    D = 6
    full = sl.sparse_arrc(y_base, y, m, D, c)
    src = sl.returned_source_index(m, D, n)
    used = np.zeros(n, dtype=bool)
    used[src[src >= 0]] = True
    y_corrupt = y.copy()
    y_corrupt[~used] = 12345.0
    masked = sl.sparse_arrc(y_base, y_corrupt, m, D, c)
    assert np.allclose(full, masked, atol=1e-12)


def test_evaluate_sparse_lab_structure():
    rng = np.random.default_rng(4)
    n = 400
    y_base = np.cumsum(rng.normal(0, 1, n)) * 0.1
    y = y_base + rng.normal(0, 1, n)
    c = _fit_corrector("ema_adaptive", seed=5)
    m = sl.make_lab_schedule(n, 12, "regular")
    res = sl.evaluate_sparse_lab(y_base, y, m, 6, c, prior_lab_value=float(y[0]))
    assert set(res) == {"base", "persistence", "arrc"}
    for key in res:
        assert {"r2", "rmse", "nrmse"} <= set(res[key])
    # supplementary lab-point-only evaluation runs and restricts support
    lab_eval = sl.evaluate_sparse_lab(y_base, y, m, 6, c, prior_lab_value=float(y[0]), eval_mask=m)
    assert np.isfinite(lab_eval["persistence"]["r2"])
