"""Model-updating baselines against the additive, training-calibrated EMA bias
correction under semi-synthetic drift.

It imports the released operators
(``sparse_lab``, ``arrc``, ``oof_residuals``, the canonical ``make_base`` /
``build_masks``) and changes none of them.

Contents
--------
kernel_pls1        PLS1 from (weighted) cross-product matrices, the kernel
                   algorithm of Dayal & MacGregor (1997, J. Chemometrics 11:73).
EWRPLS             recursive exponentially weighted PLS with forgetting factor
                   lambda (Dayal & MacGregor 1997, J. Process Control 7:169);
                   the "forgetting-factor recursive regression" arm.
MWPLS              moving-window PLS: the same estimator on the last W labels.
MWRefit            moving-window retraining of any base (used for HistGBDT),
                   refit at most once per `cadence_h` hours of process time.
EMAStream          the additive training-calibrated EMA, re-implemented as a
                   stream so that it can share the innovation gate used for the
                   robust variants; reproduces sparse_lab.sparse_arrc exactly
                   when the gate is off (asserted in updating_tests.py).
run_stream         causal deployment simulation: at step t a method has seen every
                   label s with s + D <= t, and nothing else.
select_on_training forward simulation on the training labels (first 70 % to
                   initialise, a-priori errors on the last 30 %) used to choose
                   lambda and W without touching the deployment period.
make_perturbation  semi-synthetic scenarios, applied to the deployment period only.

All "label" quantities are in the units the pipeline already uses: one row of
the FCC stream is one 10-minute step; one row of the Dow stream is one assay.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. PLS1 from cross-product matrices
# ---------------------------------------------------------------------------
def kernel_pls1(Cxx: np.ndarray, cxy: np.ndarray, n_comp: int) -> np.ndarray:
    """Regression vector B (p,) of PLS1 with `n_comp` components.

    Cxx = X'X and cxy = X'y of CENTRED data (weighted sums are fine).  Modified
    kernel algorithm (Dayal & MacGregor 1997): only X'y is deflated; the
    rotations r_a give scores t_a = X r_a directly, so B = sum_a r_a q_a.
    Equivalent to NIPALS PLS1 on the same centred data (checked against
    sklearn's PLSRegression in updating_tests.py).
    """
    p = Cxx.shape[0]
    B = np.zeros(p)
    R: List[np.ndarray] = []
    P: List[np.ndarray] = []
    c = np.array(cxy, dtype=float, copy=True)
    for _ in range(int(n_comp)):
        nrm = float(np.linalg.norm(c))
        if nrm < 1e-12:
            break
        w = c / nrm
        r = w.copy()
        for rj, pj in zip(R, P):
            r -= float(pj @ w) * rj
        Cr = Cxx @ r
        tt = float(r @ Cr)
        if tt < 1e-12:
            break
        pa = Cr / tt
        qa = float(r @ c) / tt
        c = c - tt * qa * pa
        R.append(r)
        P.append(pa)
        B += qa * r
    return B


class _LinearState:
    """Weighted sufficient statistics (s0, sx, sy, Sxx, sxy) and a lazy PLS fit."""

    def __init__(self, n_comp: int):
        self.n_comp = int(n_comp)
        self.p: Optional[int] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self._dirty = True

    def _alloc(self, p: int) -> None:
        self.p = p
        self.s0 = 0.0
        self.sx = np.zeros(p)
        self.sy = 0.0
        self.Sxx = np.zeros((p, p))
        self.sxy = np.zeros(p)

    def _refit(self) -> None:
        if self.s0 <= 1.0:
            # one label or none: predict the weighted mean
            self.coef_ = np.zeros(self.p)
            self.intercept_ = float(self.sy / self.s0) if self.s0 > 0 else 0.0
            self._dirty = False
            return
        mx = self.sx / self.s0
        my = self.sy / self.s0
        Cxx = self.Sxx - self.s0 * np.outer(mx, mx)
        cxy = self.sxy - self.s0 * mx * my
        k = max(1, min(self.n_comp, int(np.floor(self.s0)) - 1))
        B = kernel_pls1(Cxx, cxy, k)
        self.coef_ = B
        self.intercept_ = float(my - mx @ B)
        self._dirty = False

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        if self._dirty:
            self._refit()
        return Xs @ self.coef_ + self.intercept_


class EWRPLS(_LinearState):
    """Recursive exponentially weighted PLS (forgetting factor `lam`).

    s <- lam * s + (new label).  The effective memory is 1/(1 - lam) labels;
    lam = 1 is recursive PLS without forgetting (the batch PLS of all labels so
    far).  X is pre-scaled with the fixed training scaler; centring follows the
    exponentially weighted means, so the intercept adapts at rate 1 - lam.
    """

    name = "EW-RPLS"

    def __init__(self, n_comp: int, lam: float):
        super().__init__(n_comp)
        self.lam = float(lam)

    def init_batch(self, Xs: np.ndarray, y: np.ndarray) -> "EWRPLS":
        Xs = np.asarray(Xs, float)
        y = np.asarray(y, float).ravel()
        n, p = Xs.shape
        self._alloc(p)
        if self.lam >= 1.0:
            w = np.ones(n)
        else:
            w = self.lam ** (n - 1 - np.arange(n, dtype=float))
            w[w < 1e-300] = 0.0
        self.s0 = float(w.sum())
        self.sx = w @ Xs
        self.sy = float(w @ y)
        Xw = Xs * w[:, None]
        self.Sxx = Xw.T @ Xs
        self.sxy = Xw.T @ y
        self._dirty = True
        return self

    def update(self, xs: np.ndarray, y: float, t_h: float = 0.0) -> None:  # noqa: ARG002
        lam = self.lam
        self.s0 = lam * self.s0 + 1.0
        self.sx = lam * self.sx + xs
        self.sy = lam * self.sy + y
        self.Sxx *= lam
        self.Sxx += np.outer(xs, xs)
        self.sxy = lam * self.sxy + xs * y
        self._dirty = True


class MWPLS(_LinearState):
    """Moving-window PLS on the last `W` labels (rectangular window).

    Same estimator as EWRPLS (fixed training scaler, window centring, same
    number of components) with uniform weights inside the window: the two
    differ only in how old labels are forgotten.  Window sums are updated by
    add / remove and recomputed exactly every `recompute_every` updates.
    """

    name = "MW-PLS"

    def __init__(self, n_comp: int, W: int, recompute_every: int = 500):
        super().__init__(n_comp)
        self.W = int(W)
        self.recompute_every = int(recompute_every)
        self._X: List[np.ndarray] = []
        self._y: List[float] = []
        self._n_upd = 0

    def _recompute(self) -> None:
        X = np.asarray(self._X[-self.W:], float)
        y = np.asarray(self._y[-self.W:], float)
        self.s0 = float(len(y))
        self.sx = X.sum(0)
        self.sy = float(y.sum())
        self.Sxx = X.T @ X
        self.sxy = X.T @ y
        self._dirty = True

    def init_batch(self, Xs: np.ndarray, y: np.ndarray) -> "MWPLS":
        Xs = np.asarray(Xs, float)
        y = np.asarray(y, float).ravel()
        self._alloc(Xs.shape[1])
        self._X = [row for row in Xs[-self.W:]]
        self._y = list(y[-self.W:])
        self._recompute()
        return self

    def update(self, xs: np.ndarray, y: float, t_h: float = 0.0) -> None:  # noqa: ARG002
        self._X.append(np.array(xs, float))
        self._y.append(float(y))
        self.s0 += 1.0
        self.sx = self.sx + xs
        self.sy += y
        self.Sxx += np.outer(xs, xs)
        self.sxy = self.sxy + xs * y
        if len(self._y) > self.W:
            xo = self._X.pop(0)
            yo = self._y.pop(0)
            self.s0 -= 1.0
            self.sx = self.sx - xo
            self.sy -= yo
            self.Sxx -= np.outer(xo, xo)
            self.sxy = self.sxy - xo * yo
        self._n_upd += 1
        if self._n_upd % self.recompute_every == 0:
            self._recompute()
        self._dirty = True


class MWRefit:
    """Moving-window retraining of an arbitrary base model.

    Keeps every returned label; refits `factory()` on the last `W` of them when
    at least one new label has arrived and at least `cadence_h` hours of process
    time have passed since the previous refit (cadence 0 = refit on every
    label).  Between refits the last fitted model predicts.
    """

    name = "MW-refit"

    def __init__(self, factory: Callable[[], object], W: int, cadence_h: float):
        self.factory = factory
        self.W = int(W)
        self.cadence_h = float(cadence_h)
        self._X: List[np.ndarray] = []
        self._y: List[float] = []
        self.model_ = None
        self._last_fit_h = -np.inf
        self._pending = 0
        self.n_refits = 0

    def _fit(self) -> None:
        X = np.asarray(self._X[-self.W:], float)
        y = np.asarray(self._y[-self.W:], float)
        m = self.factory()
        with np.errstate(all="ignore"):
            m.fit(X, y)
        self.model_ = m
        self._pending = 0
        self.n_refits += 1

    def init_batch(self, X: np.ndarray, y: np.ndarray, t_h: float = 0.0) -> "MWRefit":
        self._X = [row for row in np.asarray(X, float)]
        self._y = list(np.asarray(y, float).ravel())
        self._fit()
        self._last_fit_h = float(t_h)
        self.n_refits = 0
        return self

    def update(self, x: np.ndarray, y: float, t_h: float = 0.0) -> None:
        self._X.append(np.array(x, float))
        self._y.append(float(y))
        self._pending += 1
        # memory: only the last W rows are ever used
        if len(self._y) > 4 * self.W + 100:
            self._X = self._X[-self.W:]
            self._y = self._y[-self.W:]
        if self._pending > 0 and (t_h - self._last_fit_h) >= self.cadence_h:
            self._fit()
            self._last_fit_h = float(t_h)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X, float)), float).ravel()


class Frozen:
    """Fitted once on the training labels and never updated.

    The matched static control for the dual arms: the same estimator, the same
    training-only selection of components and bias-layer alpha by forward
    simulation, but no model updating.  The dual arm minus this arm isolates
    the effect of updating from the effect of re-selecting k and alpha.
    """

    name = "frozen"

    def __init__(self, est):
        self.est = est

    def init_batch(self, X, y, t_h: float = 0.0):  # noqa: ARG002
        self.est.init_batch(X, y)
        return self

    def update(self, x, y, t_h: float = 0.0):  # noqa: ARG002
        return None

    def predict(self, X):
        return self.est.predict(X)


class ScaledLinear:
    """Wrap EWRPLS / MWPLS so they take raw X (fixed training scaler applied)."""

    def __init__(self, est, mean: np.ndarray, scale: np.ndarray):
        self.est = est
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.name = est.name

    def _s(self, X):
        return (np.asarray(X, float) - self.mean) / self.scale

    def init_batch(self, X, y, t_h: float = 0.0):  # noqa: ARG002
        self.est.init_batch(self._s(X), y)
        return self

    def update(self, x, y, t_h: float = 0.0):
        self.est.update(self._s(x[None, :])[0], float(y), t_h)

    def predict(self, X):
        return self.est.predict(self._s(X))


# ---------------------------------------------------------------------------
# 2. The additive control as a stream (shares the gate with the updaters)
# ---------------------------------------------------------------------------
class EMAStream:
    """Training-calibrated EMA bias correction on a fixed static base.

    State d (initialised at the OOF residual mean r0); at the return of label s
    the base residual r_s = y_s - f(x_s) updates d <- alpha r_s + (1-alpha) d;
    prediction f(x_t) + clip(d).  Identical to RecursiveResidualCorrector
    (mode ema / ema_adaptive) applied through sparse_lab.sparse_arrc.
    """

    name = "EMA"

    def __init__(self, yb_stream: np.ndarray, alpha: float, r0: float, clip: Optional[float]):
        self.yb = np.asarray(yb_stream, float)
        self.alpha = float(alpha)
        self.d = float(r0)
        self.clip = clip

    def predict_idx(self, idx: np.ndarray) -> np.ndarray:
        adj = self.d if self.clip is None else float(np.clip(self.d, -self.clip, self.clip))
        return self.yb[idx] + adj

    def update_idx(self, s: int, y: float) -> None:
        r = float(y) - float(self.yb[s])
        self.d = self.alpha * r + (1.0 - self.alpha) * self.d


# ---------------------------------------------------------------------------
# 3. Innovation gate (the same robust treatment for every method)
# ---------------------------------------------------------------------------
@dataclass
class Gate:
    """The same robust treatment for every method.

    innovation = returned value minus the method's own prediction of that
    sample, made just before the update.  The scale is 1.4826 * MAD of the last
    `window` raw innovations (seeded with the method's training-period value
    `scale` until 10 deployment innovations exist), so it follows the
    deployment volatility instead of trusting the training estimate.

    mode "huber"  (default): the innovation used for the update is clipped to
                  +/- c * scale (winsorised label), so a gross error moves the
                  state by at most c robust SDs and a genuine change is still
                  followed, more slowly.
    mode "reject": a label beyond c * scale is skipped, at most
                  `max_consecutive` times in a row.
    """

    c: float
    scale: float
    mode: str = "huber"
    window: int = 50
    max_consecutive: int = 2
    _run: int = 0
    n_rejected: int = 0
    n_clipped: int = 0

    def __post_init__(self):
        self._buf: List[float] = []

    def _scale(self) -> float:
        if len(self._buf) >= 10:
            e = np.asarray(self._buf[-self.window:], float)
            mad = float(np.median(np.abs(e - np.median(e))))
            if mad > 1e-12:
                return 1.4826 * mad
        return float(self.scale)

    def filter(self, innovation: float) -> Optional[float]:
        """Innovation to use for the update, or None to skip the label."""
        sc = self._scale()
        self._buf.append(float(innovation))
        if not np.isfinite(sc) or sc <= 0:
            return innovation
        lim = self.c * sc
        if abs(innovation) <= lim:
            self._run = 0
            return innovation
        if self.mode == "huber":
            self.n_clipped += 1
            return float(np.sign(innovation) * lim)
        if self._run < self.max_consecutive:
            self._run += 1
            self.n_rejected += 1
            return None
        self._run = 0
        return innovation


def robust_scale(e: np.ndarray) -> float:
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if e.size < 5:
        return float("nan")
    mad = float(np.median(np.abs(e - np.median(e))))
    return 1.4826 * mad if mad > 1e-12 else float(np.std(e))


# ---------------------------------------------------------------------------
# 4. Causal stream simulation
# ---------------------------------------------------------------------------
def return_schedule(mask: np.ndarray, D: int, n: int) -> List[Tuple[int, int]]:
    """[(return_step, sample_index)] for labels returning inside the stream."""
    s = np.flatnonzero(np.asarray(mask, bool))
    tau = s + int(D)
    keep = tau < n
    return list(zip(tau[keep].tolist(), s[keep].tolist()))


def run_stream(model, X: np.ndarray, y_lab: np.ndarray, mask: np.ndarray, D: int,
               t_hours: np.ndarray, gate: Optional[Gate] = None, alpha: Optional[float] = None,
               d0: float = 0.0) -> Dict[str, np.ndarray]:
    """Deploy an updating model over the stream (optionally with a bias layer).

    Predictions at step t use every label s with mask[s] and s + D <= t (label
    values read from `y_lab`, the returned and possibly contaminated values).
    `model` has predict(X) and update(x, y, t_h); it must already hold its
    training-period state.

    alpha = None   pure model updating: yhat_t = f_t(x_t).
    alpha in (0,1] dual updating (model update plus an EMA bias layer on the
                   updated model's own residuals, as in RPLS-with-bias-update
                   schemes): yhat_t = f_t(x_t) + d_t, d <- alpha (y_s - f(x_s)) +
                   (1 - alpha) d at each return, with f(x_s) taken before the
                   model absorbs label s.
    The gate (if any) acts on the full innovation y_s - yhat(x_s) and the same
    (clipped) label value feeds both layers.
    Returns yhat, the a-priori model prediction of each returned label (`prior`,
    without the bias layer), the bias state after each return and an accepted flag.
    """
    n = len(X)
    yhat = np.empty(n)
    sched = return_schedule(mask, D, n)
    prior = np.full(len(sched), np.nan)
    dstate = np.full(len(sched), np.nan)
    acc = np.ones(len(sched), bool)
    d = float(d0) if alpha is not None else 0.0
    cur = 0
    for i, (tau, s) in enumerate(sched):
        if tau > cur:
            yhat[cur:tau] = model.predict(X[cur:tau]) + d
            cur = tau
        prior[i] = float(model.predict(X[s:s + 1])[0])
        y_use = float(y_lab[s])
        if gate is not None:
            e = gate.filter(y_use - (prior[i] + d))
            if e is None:
                acc[i] = False
                dstate[i] = d
                continue
            y_use = prior[i] + d + e
        if alpha is not None:
            d = alpha * (y_use - prior[i]) + (1.0 - alpha) * d
        dstate[i] = d
        model.update(X[s], y_use, float(t_hours[tau]))
    if cur < n:
        yhat[cur:] = model.predict(X[cur:]) + d
    return {"yhat": yhat, "prior": prior, "dstate": dstate, "accepted": acc,
            "label_idx": np.array([s for _, s in sched], int),
            "ret_step": np.array([t for t, _ in sched], int)}


def bias_layer_post(out: Dict[str, np.ndarray], y_lab: np.ndarray, alpha: float, d0: float
                    ) -> np.ndarray:
    """Add an EMA bias layer to a PURE run_stream output, exactly.

    Without a gate the model update does not depend on the bias layer, so the
    dual-updating prediction is the pure prediction plus the zero-order-held
    EMA of the a-priori model errors.  Equal to run_stream(..., alpha=alpha)
    (asserted in updating_tests.py) at a fraction of the cost.
    """
    e = np.asarray(y_lab, float)[out["label_idx"]] - out["prior"]
    d = np.empty(len(e))
    cur = float(d0)
    for i, v in enumerate(e):
        cur = alpha * v + (1.0 - alpha) * cur
        d[i] = cur
    n = len(out["yhat"])
    pos = np.searchsorted(out["ret_step"], np.arange(n), side="right") - 1
    corr = np.where(pos >= 0, d[np.clip(pos, 0, None)] if len(d) else 0.0, d0)
    return out["yhat"] + corr


def dual_errors(e: np.ndarray, alpha: Optional[float]) -> np.ndarray:
    """Training-simulation errors of the dual scheme from the pure a-priori errors.

    The bias layer starts at 0 (the model was just fitted) and is updated with
    each a-priori model error after that label has been predicted.
    """
    e = np.asarray(e, float)
    if alpha is None:
        return e
    out = np.empty_like(e)
    d = 0.0
    for i, v in enumerate(e):
        out[i] = v - d
        d = alpha * v + (1.0 - alpha) * d
    return out


class FrozenStream:
    """The static base as a 'model' for run_stream: X is the step index column."""

    name = "static"

    def __init__(self, yb_stream: np.ndarray):
        self.yb = np.asarray(yb_stream, float)

    def predict(self, Xidx: np.ndarray) -> np.ndarray:
        return self.yb[np.asarray(Xidx)[:, 0].astype(int)]

    def update(self, x, y, t_h=0.0):  # noqa: ARG002
        return None


def run_ema_stream(ema: EMAStream, n: int, y_lab: np.ndarray, mask: np.ndarray, D: int,
                   gate: Optional[Gate] = None) -> Dict[str, np.ndarray]:
    yhat = np.empty(n)
    sched = return_schedule(mask, D, n)
    prior = np.full(len(sched), np.nan)
    acc = np.ones(len(sched), bool)
    cur = 0
    for i, (tau, s) in enumerate(sched):
        if tau > cur:
            yhat[cur:tau] = ema.predict_idx(np.arange(cur, tau))
            cur = tau
        prior[i] = float(ema.predict_idx(np.array([s]))[0])
        y_use = float(y_lab[s])
        if gate is not None:
            e = gate.filter(y_use - prior[i])
            if e is None:
                acc[i] = False
                continue
            y_use = prior[i] + e
        ema.update_idx(s, y_use)
    if cur < n:
        yhat[cur:] = ema.predict_idx(np.arange(cur, n))
    return {"yhat": yhat, "prior": prior, "accepted": acc,
            "label_idx": np.array([s for _, s in sched], int)}


# ---------------------------------------------------------------------------
# 5. Training-only selection of lambda / W (forward simulation)
# ---------------------------------------------------------------------------
def forward_sim_labels(make_model: Callable[[], object], X_lab: np.ndarray, y_lab: np.ndarray,
                       t_lab_h: np.ndarray, frac_init: float = 0.7) -> np.ndarray:
    """A-priori errors on the last (1 - frac_init) of a label sequence.

    The model is initialised on the first `frac_init` labels, then each later
    label is predicted from all earlier labels before it is used (one step of
    the recursion is one returned label, as in the EMA's alpha selection).
    """
    n = len(y_lab)
    cut = max(10, int(frac_init * n))
    m = make_model()
    m.init_batch(X_lab[:cut], y_lab[:cut], float(t_lab_h[cut - 1]))
    err = np.empty(n - cut)
    for j, i in enumerate(range(cut, n)):
        err[j] = float(y_lab[i]) - float(m.predict(X_lab[i:i + 1])[0])
        m.update(X_lab[i], float(y_lab[i]), float(t_lab_h[i]))
    return err


def select_on_training(make_model_for: Callable[[object], Callable[[], object]], grid: Sequence,
                       X_lab: np.ndarray, y_lab: np.ndarray, t_lab_h: np.ndarray
                       ) -> Tuple[object, Dict[object, float], Dict[object, np.ndarray]]:
    mses: Dict[object, float] = {}
    errs: Dict[object, np.ndarray] = {}
    for g in grid:
        e = forward_sim_labels(make_model_for(g), X_lab, y_lab, t_lab_h)
        errs[g] = e
        mses[g] = float(np.mean(e ** 2))
    best = min(grid, key=lambda g: mses[g])
    return best, mses, errs


def ema_training_innovations(oof_resid: np.ndarray, alpha: float) -> np.ndarray:
    """Innovations of the EMA on its own alpha-selection split (70/30 of the
    OOF residual series, state seeded with the mean of the first 70 %)."""
    r = np.asarray(oof_resid, float)
    n = len(r)
    split = max(5, int(0.7 * n))
    d = float(np.mean(r[:split]))
    out = []
    for v in r[split:]:
        out.append(v - d)
        d = alpha * v + (1 - alpha) * d
    return np.asarray(out)


# ---------------------------------------------------------------------------
# 6. Semi-synthetic perturbations (deployment period only)
# ---------------------------------------------------------------------------
SCENARIOS = ("none", "bias_step", "gain_step", "gain_drift", "outliers")


def make_perturbation(scenario: str, y: np.ndarray, u: np.ndarray, z: np.ndarray, *,
                      sigma_y: float, slope: float, size: float, label_mask: np.ndarray,
                      seed: int, t_change: float = 0.25, outlier_p: float = 0.05,
                      outlier_k: float = 5.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_lab, outlier_flag) for the deployment stream.

    u          process-time fraction in [0, 1] (FCC: step / (n-1); Dow: assay hours)
    z          the perturbed input, standardised with TRAINING statistics
    sigma_y    SD of the retained training labels
    slope      training slope of y on z (cov(y, z) / var(z)), i.e. the existing
               sensitivity of the target to that input
    size       bias_step: offset in units of sigma_y
               gain_step: relative gain change (0.5 = sensitivity +50 % from t_change on)
               gain_drift: relative gain change reached at the end of the period,
                           growing linearly from 0 at the start
    outliers   y_lab = y + s * outlier_k * sigma_y on a Bernoulli(outlier_p) subset of
               the RETURNED labels (random sign); scoring uses the clean y.
    """
    y = np.asarray(y, float)
    u = np.asarray(u, float)
    z = np.asarray(z, float)
    step = (u >= t_change).astype(float)
    if scenario == "none":
        delta = np.zeros_like(y)
    elif scenario == "bias_step":
        delta = size * sigma_y * step
    elif scenario == "gain_step":
        delta = size * slope * z * step
    elif scenario == "gain_drift":
        delta = size * slope * z * np.clip(u, 0.0, 1.0)
    elif scenario == "outliers":
        delta = np.zeros_like(y)
    else:
        raise ValueError(scenario)
    y_true = y + delta
    y_lab = y_true.copy()
    flag = np.zeros(len(y), bool)
    if scenario == "outliers":
        rng = np.random.default_rng(seed)
        lab = np.flatnonzero(np.asarray(label_mask, bool))
        hit = lab[rng.uniform(size=lab.size) < outlier_p]
        sign = rng.choice([-1.0, 1.0], size=hit.size)
        y_lab[hit] = y_true[hit] + sign * outlier_k * sigma_y
        flag[hit] = True
    return y_true, y_lab, flag


def zoh_unexplained_fraction(z: np.ndarray, mask: np.ndarray, D: int) -> float:
    """Share of var(z) a zero-order hold of z at the returned-label times misses.

    E[(z_t - z_src(t))^2] / var(z): the part of an input-driven perturbation an
    additive, held correction cannot follow between returns.
    """
    import sparse_lab as sl  # released operator

    src = sl.returned_source_index(np.asarray(mask, bool), D, len(z))
    ok = src >= 0
    v = float(np.var(z[ok]))
    return float(np.mean((z[ok] - z[src[ok]]) ** 2) / v) if v > 0 else float("nan")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    e = y_true - y_pred
    mse = float(np.mean(e ** 2))
    v = float(np.var(y_true))
    return {"mse": mse, "r2": 1.0 - mse / v if v > 0 else float("nan"),
            "mae": float(np.mean(np.abs(e)))}
