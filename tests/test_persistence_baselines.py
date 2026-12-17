"""Sanity tests for the time-series-correct persistence baselines."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from persistence_baselines import (  # noqa: E402
    persistence_at_k,
    persistence_plus_base_change,
    r2_persistence,
)


def test_persistence_uses_train_tail_for_t_lt_k():
    """t < k: prediction must come from the train tail, not from eval[0]."""
    y_train = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_eval = np.array([60.0, 70.0, 80.0, 90.0])
    k = 3
    pred = persistence_at_k(y_eval, y_train, k)
    # t=0: train_idx = 5 - 3 + 0 = 2 -> train[2] = 30
    # t=1: train_idx = 5 - 3 + 1 = 3 -> train[3] = 40
    # t=2: train_idx = 5 - 3 + 2 = 4 -> train[4] = 50
    # t=3: t >= k -> eval[0] = 60
    expected = np.array([30.0, 40.0, 50.0, 60.0])
    np.testing.assert_allclose(pred, expected)


def test_persistence_naive_initialization_is_biased_toward_zero_error_at_t0():
    """The old naive implementation (eval[0] for t<k) gives zero error
    at t=0, biasing persistence R^2 upward. The strict version must NOT
    give zero error at t=0 unless train tail happens to equal eval[0]."""
    rng = np.random.default_rng(0)
    y_train = rng.normal(0, 1, 100)
    y_eval = rng.normal(0, 1, 50)
    k = 5
    pred = persistence_at_k(y_eval, y_train, k)
    # The first k predictions come from train tail, NOT eval[0]
    np.testing.assert_allclose(pred[:k], y_train[-k:])
    # And t=0 prediction != eval[0] (with overwhelming probability)
    assert not np.isclose(pred[0], y_eval[0])


def test_persistence_at_k_zero_collapses_to_truth():
    """k=0 should make persistence equal to truth (degenerate case)."""
    y_train = np.array([1.0, 2.0, 3.0])
    y_eval = np.array([4.0, 5.0, 6.0])
    pred = persistence_at_k(y_eval, y_train, 0)
    np.testing.assert_allclose(pred, y_eval)


def test_r2_persistence_perfect_when_constant():
    """Constant y series: persistence-at-k should give R^2 = 0 (since
    SS_tot = 0 we return 0 by convention)."""
    y_train = np.full(20, 7.0)
    y_eval = np.full(30, 7.0)
    r2 = r2_persistence(y_eval, y_train, k=3)
    # Convention: SS_tot=0 -> return 0
    assert abs(r2) < 1e-10


def test_r2_persistence_close_to_one_for_high_acf():
    """A slowly-varying series: persistence-at-k=1 should give R^2 close to 1."""
    n = 200
    y_train = np.cumsum(np.random.default_rng(0).normal(0, 0.01, 100)) + 5
    y_eval = np.cumsum(np.random.default_rng(1).normal(0, 0.01, n)) + y_train[-1]
    r2 = r2_persistence(y_eval, y_train, k=1)
    assert r2 > 0.95


def test_persistence_plus_base_change_at_alpha_1():
    """Closed-form: y_pred[t] = y_eval[t-k] + (y_base[t] - y_base[t-k]).
    Sanity: on a perfectly-linear y where y_base = y_true exactly, persistence-
    plus-base-change should give zero error at every t (the base-change term
    cancels the time-difference)."""
    # Construct a linear truth
    n_train, n_eval, k = 50, 80, 4
    y_train = np.arange(n_train, dtype=float)
    y_eval = np.arange(n_train, n_train + n_eval, dtype=float)
    # y_base = y_true (perfect base predictor)
    y_base_train = y_train.copy()
    y_base_eval = y_eval.copy()
    pred = persistence_plus_base_change(y_eval, y_base_eval, y_train, y_base_train, k)
    np.testing.assert_allclose(pred, y_eval)


def test_persistence_handles_short_train():
    """If train is shorter than k, fall back gracefully."""
    y_train = np.array([10.0, 20.0])
    y_eval = np.array([100.0, 200.0, 300.0, 400.0])
    k = 5
    pred = persistence_at_k(y_eval, y_train, k)
    # n_tr=2, k=5
    # t=0: train_idx = 2 - 5 + 0 = -3 < 0, fallback to train[0] = 10
    # t=1: train_idx = -2 < 0, fallback to train[0]
    # t=2: train_idx = -1 < 0, fallback to train[0]
    # t=3: train_idx = 0 -> train[0] = 10
    # t=4: t >= k=5? no, t=4 < 5, train_idx = 1 -> train[1] = 20
    # but y_eval has only 4 samples. Reframe: indices are 0..3
    # t=0..3 all < k=5; train_idx = [-3, -2, -1, 0]; pred = [10, 10, 10, 10]
    expected = np.array([10.0, 10.0, 10.0, 10.0])
    np.testing.assert_allclose(pred, expected)
