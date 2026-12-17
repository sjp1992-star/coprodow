"""Deep-runner protocol (revision, 2026-11-28).

1. FCC early stopping sees only validation labels that survive the same feedback
   schedule (independent seed), never the dense validation split.
2. The Dow deep runner gives LSTM/BiLSTM/GRU the FCC-Optuna configurations, the
   protocol the paper reports (Table 1 rows reproduce only with these).
3. Constant-gain OBL rules are plain fixed-gain EMA with the canonical r0 / clip.
"""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the deep runners import torch first

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)

import run_sparse_lab_deep as rdeep  # noqa: E402
import run_sparse_lab_dow_deep as rdd  # noqa: E402
import sparse_lab as sl  # noqa: E402
from arrc import RecursiveResidualCorrector  # noqa: E402

N_VA = 10399  # FCC validation split (80/10/10 of the 10-step windows)


@pytest.mark.parametrize("ret", [50, 10, 1])
def test_val_mask_rate_matches_retention(ret):
    m = rdeep.build_val_mask("random_uniform", float(ret), N_VA, 42)
    assert m.dtype == bool and m.shape == (N_VA,)
    p = ret / 100.0
    sd = np.sqrt(N_VA * p * (1 - p))
    assert abs(m.sum() - N_VA * p) < 5 * sd


def test_val_mask_independent_of_train_and_test_masks():
    seed, ret = 42, 10.0
    mtr, mte = rdeep.build_masks("random_uniform", ret, N_VA, N_VA, seed)
    mva = rdeep.build_val_mask("random_uniform", ret, N_VA, seed)
    assert not np.array_equal(mva, mtr) and not np.array_equal(mva, mte)
    # same generator, seed s + 2000: a pure function of time and seed
    ref = sl.make_lab_schedule(N_VA, 0, "random_uniform", seed=seed + 2000, p=ret / 100.0)
    assert np.array_equal(mva, ref)
    assert np.array_equal(mva, rdeep.build_val_mask("random_uniform", ret, N_VA, seed))


def test_val_mask_other_schedules_use_val_seed():
    for sched, param in [("regular", 6), ("jittered", 6), ("dow_matched", 1)]:
        m = rdeep.build_val_mask(sched, param, 2000, 52)
        assert m.dtype == bool and m.shape == (2000,) and m.sum() > 0


def test_dow_recurrent_config_is_fcc_optuna():
    with open(rdd._FCC_HP) as f:
        hp = json.load(f)
    saved = {m: dict(rdd.TUNED[m]) for m in rdd.RECURRENT}
    try:
        src = rdd.apply_recurrent_config("fcc-optuna")
        if rdd.HP_SOURCE.startswith("dow-optuna"):
            pytest.skip("DOW_DEEP_HPARAMS override active")
        assert src.endswith("recurrent-fcc-optuna")
        for m in rdd.RECURRENT:
            assert rdd.TUNED[m] == hp[m]["params"]
        # the FCC runner already used exactly these
        for m in rdd.RECURRENT:
            assert rdeep.TUNED[m] == hp[m]["params"]
    finally:
        for m, v in saved.items():
            rdd.TUNED[m] = v


def test_constant_gain_rules_are_fixed_gain_ema():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    yb = y + 0.5 + rng.normal(scale=0.3, size=300)
    for name, k in rdeep.CONST_K.items():
        c = RecursiveResidualCorrector(mode="ema", ema_alpha=k, max_abs_adjust_sigma=18.0).fit(y, yb)
        assert c.ema_alpha == pytest.approx(k)
        ref = RecursiveResidualCorrector(mode="ema", max_abs_adjust_sigma=18.0).fit(y, yb)
        assert c.r0_ == pytest.approx(ref.r0_) and c.resid_std_ == pytest.approx(ref.resid_std_)
    assert set(rdeep.CONST_K) <= set(rdeep.EVAL_MODES) and set(rdd.CONST_K) <= set(rdd.EVAL_MODES)
    assert rdeep.ALL_MODES == rdd.ALL_MODES  # canonical seven unchanged
