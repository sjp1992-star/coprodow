#!/usr/bin/env python3
"""Checks of the model-updating code (from the package root, FCC data in place):
    python analysis/updating/updating_tests.py [--quick]

1. kernel_pls1 == sklearn PLSRegression on the same scaled data.
2. EWRPLS(lam=1) after init_batch == batch PLS; MWPLS with W >= n == batch PLS.
3. EMAStream through run_ema_stream == sparse_lab.sparse_arrc (canonical operator).
4. run_stream is causal: predictions at t do not change if labels returned after t change.
5. The canonical FCC 10 % PLS cell (seed 42) reproduces base / persistence / EMA R2.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))      # the package's src/
sys.path.insert(0, HERE)

import updating_core as tc  # noqa: E402


def test_kernel_pls():
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    n, p = 400, 30
    X = rng.normal(size=(n, p)) @ rng.normal(size=(p, p)) * 0.3
    y = X[:, :5].sum(1) + rng.normal(size=n)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    for k in (1, 3, 6):
        ref = PLSRegression(n_components=k).fit(Xs, y).predict(Xs).ravel()
        st = tc.EWRPLS(k, 1.0).init_batch(Xs, y)
        got = st.predict(Xs)
        assert np.max(np.abs(ref - got)) < 1e-8, (k, np.max(np.abs(ref - got)))
        mw = tc.MWPLS(k, W=10_000).init_batch(Xs, y)
        assert np.max(np.abs(ref - mw.predict(Xs))) < 1e-8
    # recursive updates == batch on the concatenation (lam = 1)
    st = tc.EWRPLS(4, 1.0).init_batch(Xs[:300], y[:300])
    for i in range(300, n):
        st.update(Xs[i], y[i])
    ref = PLSRegression(n_components=4).fit(Xs, y).predict(Xs).ravel()
    assert np.max(np.abs(ref - st.predict(Xs))) < 1e-8
    # forgetting: lam < 1 equals weighted batch with weights lam^(n-1-i)
    lam = 0.98
    st = tc.EWRPLS(4, lam).init_batch(Xs[:300], y[:300])
    for i in range(300, n):
        st.update(Xs[i], y[i])
    st2 = tc.EWRPLS(4, lam).init_batch(Xs, y)
    assert np.max(np.abs(st.predict(Xs) - st2.predict(Xs))) < 1e-8
    # moving window == batch PLS on the last W rows (fixed training scaling, so
    # sklearn's per-window rescaling is switched off for the reference)
    W = 120
    mw = tc.MWPLS(4, W=W, recompute_every=7).init_batch(Xs[:200], y[:200])
    for i in range(200, n):
        mw.update(Xs[i], y[i])
    ref = PLSRegression(n_components=4, scale=False).fit(Xs[-W:], y[-W:]).predict(Xs).ravel()
    assert np.max(np.abs(ref - mw.predict(Xs))) < 1e-7
    print("[ok] kernel PLS, EW-RPLS and MW-PLS match sklearn PLSRegression")


def test_ema_and_causality():
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    rng = np.random.default_rng(1)
    n = 3000
    y = np.cumsum(rng.normal(size=n)) * 0.05
    yb = y + 0.3 * rng.normal(size=n) + 0.5
    mask = rng.uniform(size=n) < 0.05
    resid_tr = 0.5 + 0.3 * rng.normal(size=500)
    c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=18.0)
    c.fit(resid_tr, np.zeros(500))
    for D in (0, 1, 3):
        ref = sl.sparse_arrc(yb, y, mask, D, c)
        clip = c.max_abs_adjust_sigma * c.resid_std_
        ema = tc.EMAStream(yb, c.ema_alpha, c.r0_, clip)
        got = tc.run_ema_stream(ema, n, y, mask, D)["yhat"]
        assert np.max(np.abs(ref - got)) < 1e-12, D
    print("[ok] EMAStream == sparse_lab.sparse_arrc (D = 0, 1, 3)")

    # causality of run_stream: perturb labels returned after t* -> yhat[:t*+1] unchanged
    p = 8
    X = rng.normal(size=(n, p))
    yy = X @ rng.normal(size=p) + 0.1 * rng.normal(size=n)
    t_h = np.arange(n) / 6.0
    for D in (0, 2):
        m1 = tc.EWRPLS(3, 0.99).init_batch(X[:200], yy[:200])
        out1 = tc.run_stream(m1, X, yy, mask, D, t_h)["yhat"]
        tstar = 1500
        y2 = yy.copy()
        y2[tstar - D + 1:] += 10.0          # labels that return strictly after t*
        m2 = tc.EWRPLS(3, 0.99).init_batch(X[:200], yy[:200])
        out2 = tc.run_stream(m2, X, y2, mask, D, t_h)["yhat"]
        assert np.allclose(out1[:tstar + 1], out2[:tstar + 1]), D
        assert not np.allclose(out1[tstar + 1:], out2[tstar + 1:])
    print("[ok] run_stream is causal (D = 0, 2)")

    # dual updating: post-processed bias layer == explicit dual run (no gate)
    for D in (0, 1):
        m1 = tc.EWRPLS(3, 0.98).init_batch(X[:200], yy[:200])
        pure = tc.run_stream(m1, X, yy, mask, D, t_h)
        post = tc.bias_layer_post(pure, yy, 0.6, 0.05)
        m2 = tc.EWRPLS(3, 0.98).init_batch(X[:200], yy[:200])
        dual = tc.run_stream(m2, X, yy, mask, D, t_h, alpha=0.6, d0=0.05)["yhat"]
        assert np.max(np.abs(post - dual)) < 1e-10, D
    # the canonical EMA == FrozenStream with the bias layer
    for D in (0, 1, 3):
        ref = sl.sparse_arrc(yb, y, mask, D, c)
        got = tc.run_stream(tc.FrozenStream(yb), np.arange(n)[:, None], y, mask, D, t_h,
                            alpha=c.ema_alpha, d0=c.r0_)["yhat"]
        assert np.max(np.abs(ref - got)) < 1e-12, D
    print("[ok] dual bias layer: post-processing == explicit run; FrozenStream EMA == sparse_arrc")


def test_canonical_cell():
    """FCC 10 %, PLS, seed 42: the numbers of results/sparse_lab/fcc_sparse_lab_classical.csv."""
    import sparse_lab as sl
    from arrc import RecursiveResidualCorrector
    from oof_residuals import oof_base_residuals
    import run_sparse_lab_sweep as runner
    from run_base_model_swap import load_fcc
    d = load_fcc()
    Xtr, Xte, ytr, yte = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
    mtr, mte = runner.build_masks("random_uniform", 10.0, len(ytr), len(yte), 42)
    tr = np.flatnonzero(mtr)
    base = runner.make_base("PLS", 42, d["kiv_indices"])
    base.fit(Xtr[tr], ytr[tr])
    yb = np.asarray(base.predict(Xte), float)

    def _fp(a, b, c_):
        m = runner.make_base("PLS", 42, d["kiv_indices"])
        m.fit(a, b)
        return m.predict(c_)
    y_oof, yb_oof = oof_base_residuals(_fp, Xtr[tr], ytr[tr], n_splits=5)
    c = RecursiveResidualCorrector(mode="ema_adaptive", max_abs_adjust_sigma=18.0)
    c.fit(y_oof, yb_oof)
    ev = sl.honest_eval_mask(mte, 0, len(yte))
    arrc = sl.sparse_arrc(yb, yte, mte, 0, c)
    pers = sl.sparse_persistence(yte, mte, 0, prior_lab_value=float(ytr[tr][-1]))
    got = (sl._metrics(yte[ev], yb[ev])["r2"], sl._metrics(yte[ev], pers[ev])["r2"],
           sl._metrics(yte[ev], arrc[ev])["r2"], c.ema_alpha)
    ref = (0.39876, 0.93876, 0.95252, 0.95)
    print("[cell] FCC PLS 10% seed42 static/pers/ema/alpha:", np.round(got, 5), " ref", ref)
    assert all(abs(g - r) < 1e-3 for g, r in zip(got, ref))
    # the kernel PLS reproduces the fitted sklearn PLS on the same scaled data
    k = base.model_.n_components_
    st = tc.ScaledLinear(tc.EWRPLS(k, 1.0), base.scaler_.mean_, base.scaler_.scale_)
    st.init_batch(Xtr[tr], ytr[tr])
    dmax = float(np.max(np.abs(st.predict(Xte) - yb)))
    print(f"[cell] n_components={k}; kernel PLS vs sklearn PLS max |diff| on test = {dmax:.2e}")
    assert dmax < 1e-6
    print("[ok] canonical FCC cell reproduced")


if __name__ == "__main__":
    test_kernel_pls()
    test_ema_and_causality()
    if "--quick" not in sys.argv:
        test_canonical_cell()
