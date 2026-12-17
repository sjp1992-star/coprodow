"""Age-aware and online-adaptive correctors.

Rules that use the age of the newest returned result (mean-reverting
persistence, time-stamped Kalman filters, the age-decayed EMA) and rules that
adapt the gain online, compared with the training-calibrated EMA under the
same returned values.  The Kalman class is also the variable-delay and
out-of-order comparator of analysis/delay/.

Everything here is additive: no canonical module is changed, and the canonical
training-calibrated EMA (``arrc.RecursiveResidualCorrector(mode="ema_adaptive")``)
is the reference every new rule is compared with.

Contents
--------
TimestampedKalmanBias
    Scalar Kalman filter for the bias ``b(t)`` of a locked base model, with
    Ornstein-Uhlenbeck (OU) dynamics in *clock time*,
        db = -theta (b - mu) dt + sqrt(q) dW,      e_tau = b(tau) + v,  v ~ N(0, r),
    so that (i) the gain of each update depends on the time elapsed since the
    previous result and (ii) between results the correction decays from the
    last estimate towards the long-run mean ``mu`` as the information ages.
    ``theta = 0`` is the random-walk special case (no decay; uncertainty grows
    linearly).  Residuals may be registered in any order (out-of-order arrival):
    the filter is re-run from the insertion point, which gives the exact
    conditional mean ``E[b(t) | results registered so far with sample time <= t]``.
fit_ou_kalman
    Maximum-likelihood estimate of ``(theta, q, r)`` from a time-stamped training
    residual series, with ``mu`` fixed to the series mean (the same Delta^(0) as
    the canonical EMA, arrc.py:159).
MeanRevertingPersistence
    Model-free age baseline: the last returned laboratory value relaxes towards
    the training-label mean, ``mu + exp(-theta * age) (y_last - mu)``, with
    ``theta`` fitted by least squares on consecutive training labels.
RollingAlphaEMA
    The training-calibrated EMA with its smoothing coefficient re-selected
    online: a bank of EMAs, one per grid value (the canonical grid), runs in
    parallel; after every returned value the alpha with the smallest one-step-
    ahead squared error over the last ``window`` returned values is deployed.
TriggLeachEMA
    Adaptive-response-rate exponential smoothing (Trigg and Leach, 1967): the
    gain is ``|smoothed error| / |smoothed absolute error|``.
DecayingEMA, select_decaying_ema
    Ablation between the EMA and the OU Kalman: Algorithm 1 whose correction
    relaxes towards ``mu`` (Delta^(0)) with the age of the newest result, i.e.
    the OU Kalman with its gain held fixed at alpha.  ``half_life = inf`` is
    the training-calibrated EMA exactly.  (alpha, half-life) are selected
    jointly on the canonical 70/30 split of the OOF residual series.

``run_*`` helpers apply each rule on the canonical fixed-delay feedback stream,
``src = sparse_lab.returned_source_index(mask, D)``, so every rule receives
exactly the returned values and timing that persistence and the canonical EMA
receive (matched information).

Time units are whatever the caller passes (hours in this study).
"""
from __future__ import annotations

import bisect
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

#: canonical alpha grid of arrc.RecursiveResidualCorrector._select_ema_alpha
CANON_ALPHA_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)


# ---------------------------------------------------------------------------
# OU / random-walk Kalman filter for the bias
# ---------------------------------------------------------------------------
def _ou_transition(theta: float, q: float, dt: float) -> Tuple[float, float]:
    """(phi, process-noise variance) of the OU bias over an interval dt >= 0."""
    if dt <= 0.0:
        return 1.0, 0.0
    if theta > 0.0:
        phi = math.exp(-theta * dt)
        w = q * (-math.expm1(-2.0 * theta * dt)) / (2.0 * theta)
        return phi, w
    return 1.0, q * dt


class TimestampedKalmanBias:
    """Scalar Kalman filter for a base model's bias, in clock time.

    Parameters
    ----------
    mu : long-run mean of the bias (prior mean, and the level the correction
         decays to as it ages).  This study uses the mean out-of-fold
         training residual, i.e. the canonical Delta^(0).
    theta : mean-reversion rate per time unit (1/h); 0 = random walk.
    q : diffusion variance per time unit.
    r : measurement-noise variance of a returned residual.
    p0 : prior variance of the bias before the first result.  Default: the
         stationary variance q / (2 theta) for theta > 0; for the random walk,
         ``p0_rw`` (default 1e6 * r, i.e. effectively diffuse).
    clip : optional bound on the applied correction (the canonical +-18 sigma
         limit; never active in practice).

    Streaming use (any arrival order)::

        kf = TimestampedKalmanBias(mu, theta, q, r)
        kf.update(sample_time, residual)       # whenever a result returns
        corr, var = kf.predict(t)              # correction at any time t
    """

    def __init__(self, mu: float = 0.0, theta: float = 0.0, q: float = 1.0,
                 r: float = 1.0, p0: Optional[float] = None,
                 p0_rw: Optional[float] = None, clip: Optional[float] = None):
        if theta < 0 or q < 0 or r <= 0:
            raise ValueError("need theta >= 0, q >= 0, r > 0")
        self.mu = float(mu)
        self.theta = float(theta)
        self.q = float(q)
        self.r = float(r)
        if p0 is None:
            if self.theta > 0:
                p0 = self.q / (2.0 * self.theta)
            else:
                p0 = 1e6 * self.r if p0_rw is None else float(p0_rw)
        self.p0 = float(p0)
        self.clip = None if clip is None else float(clip)
        self.reset()

    # -- parameters ---------------------------------------------------------
    @property
    def half_life(self) -> float:
        """Time for the correction to decay halfway to ``mu`` (inf for a random walk)."""
        return math.log(2.0) / self.theta if self.theta > 0 else float("inf")

    def params(self) -> Dict[str, float]:
        return {"mu": self.mu, "theta": self.theta, "q": self.q, "r": self.r,
                "p0": self.p0, "half_life": self.half_life}

    # -- streaming interface -----------------------------------------------
    def reset(self) -> "TimestampedKalmanBias":
        """Forget every registered result (prior: mean mu, variance p0)."""
        self._t: list = []
        self._e: list = []
        self._m: list = []
        self._P: list = []
        return self

    @property
    def n_obs(self) -> int:
        return len(self._t)

    def _refilter_from(self, j: int) -> None:
        if j == 0:
            m, P, t_prev = self.mu, self.p0, None
        else:
            m, P, t_prev = self._m[j - 1], self._P[j - 1], self._t[j - 1]
        del self._m[j:]
        del self._P[j:]
        for i in range(j, len(self._t)):
            ti = self._t[i]
            if t_prev is not None:
                phi, w = _ou_transition(self.theta, self.q, ti - t_prev)
                m = self.mu + phi * (m - self.mu)
                P = phi * phi * P + w
            F = P + self.r
            K = P / F
            m = m + K * (self._e[i] - m)
            P = P * self.r / F            # = (1 - K) P, written to stay >= 0
            self._m.append(m)
            self._P.append(P)
            t_prev = ti

    def update(self, sample_time: float, residual: float) -> "TimestampedKalmanBias":
        """Register a returned result, sampled at ``sample_time``, in any order.

        Results are kept sorted by sample time; a late (out-of-order) result is
        inserted where it belongs and the filter is re-run from there, so the
        state is exactly the one an in-order filter over the same results
        would have.  Ties keep arrival order.
        """
        st = float(sample_time)
        j = bisect.bisect_right(self._t, st)
        self._t.insert(j, st)
        self._e.insert(j, float(residual))
        self._refilter_from(j)
        return self

    def predict(self, t: float) -> Tuple[float, float]:
        """Correction (conditional mean of b(t)) and its variance at time ``t``.

        Conditions on the registered results with sample time <= t (results
        sampled after t are ignored, so the call is causal for any t).
        """
        t = float(t)
        j = bisect.bisect_right(self._t, t) - 1
        if j < 0:
            m, P = self.mu, self.p0
        else:
            phi, w = _ou_transition(self.theta, self.q, t - self._t[j])
            m = self.mu + phi * (self._m[j] - self.mu)
            P = phi * phi * self._P[j] + w
        if self.clip is not None:
            m = float(np.clip(m, -self.clip, self.clip))
        return float(m), float(P)

    # -- batch interfaces ----------------------------------------------------
    def filter_series(self, times: np.ndarray, resid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Filtered (mean, variance) after each result of an in-order series."""
        times = np.asarray(times, dtype=float).ravel()
        resid = np.asarray(resid, dtype=float).ravel()
        if np.any(np.diff(times) < 0):
            raise ValueError("filter_series needs non-decreasing times; use update() otherwise")
        n = len(times)
        mf = np.empty(n)
        Pf = np.empty(n)
        m, P = self.mu, self.p0
        for i in range(n):
            if i > 0:
                phi, w = _ou_transition(self.theta, self.q, times[i] - times[i - 1])
                m = self.mu + phi * (m - self.mu)
                P = phi * phi * P + w
            F = P + self.r
            m = m + (P / F) * (resid[i] - m)
            P = P * self.r / F
            mf[i] = m
            Pf[i] = P
        return mf, Pf

    def predict_stream(self, query_times: np.ndarray, sample_times: np.ndarray,
                       resid: np.ndarray, arrival_times: Optional[np.ndarray] = None,
                       return_var: bool = False):
        """Correction at each query time from results that have arrived by then.

        A result i is used at query time t iff ``arrival_times[i] <= t``
        (default: arrival = sample time, i.e. no delay).  Arrival order is
        arbitrary; out-of-order arrivals are handled exactly.  The filter is
        reset first, so the output depends only on the arguments.
        """
        qt = np.asarray(query_times, dtype=float).ravel()
        st = np.asarray(sample_times, dtype=float).ravel()
        ev = np.asarray(resid, dtype=float).ravel()
        at = st.copy() if arrival_times is None else np.asarray(arrival_times, dtype=float).ravel()
        if not (len(st) == len(ev) == len(at)):
            raise ValueError("sample_times, resid and arrival_times must have equal length")
        if np.any(at < st):
            raise ValueError("a result cannot arrive before it is sampled")
        order_q = np.argsort(qt, kind="stable")
        order_a = np.argsort(at, kind="stable")
        out = np.empty(len(qt))
        var = np.empty(len(qt))
        self.reset()
        k = 0
        for qi in order_q:
            t = qt[qi]
            while k < len(order_a) and at[order_a[k]] <= t:
                i = order_a[k]
                self.update(st[i], ev[i])
                k += 1
            out[qi], var[qi] = self.predict(t)
        return (out, var) if return_var else out


def kalman_loglik(times: np.ndarray, resid: np.ndarray, mu: float, theta: float,
                  lam: float, drop_first: bool = True) -> Tuple[float, float]:
    """Concentrated Gaussian log-likelihood of an in-order residual series.

    The OU model is parameterised by ``theta`` and ``lam = q / r``; the scale
    ``r`` is concentrated out analytically (all variances scale with it).
    Returns ``(loglik, r_hat)``.  The first innovation is dropped so that the
    random walk (diffuse prior) and the OU (stationary prior) are compared on
    the same observations.
    """
    times = np.asarray(times, dtype=float)
    e = (np.asarray(resid, dtype=float) - mu).tolist()
    n = len(e)
    dt = np.diff(times, prepend=times[0] if n else 0.0)
    dt = np.maximum(dt, 0.0)
    # transition coefficients for every interval, vectorised; the loop below is arithmetic only
    if theta > 0:
        phi = np.exp(-theta * dt)
        wv = lam * (-np.expm1(-2.0 * theta * dt)) / (2.0 * theta)
        P = lam / (2.0 * theta)
    else:
        phi = np.ones_like(dt)
        wv = lam * dt
        P = 1e6
    phi2 = (phi * phi).tolist()
    phi = phi.tolist()
    wv = wv.tolist()
    m = 0.0
    s_nu2 = 0.0
    s_logF = 0.0
    n_used = 0
    log = math.log
    for i in range(n):
        if i > 0:
            m *= phi[i]
            P = phi2[i] * P + wv[i]
        F = P + 1.0
        nu = e[i] - m
        if i > 0 or not drop_first:
            s_nu2 += nu * nu / F
            s_logF += log(F)
            n_used += 1
        m += (P / F) * nu
        P = P / F
    if n_used == 0:
        return -np.inf, float("nan")
    r_hat = s_nu2 / n_used
    if r_hat <= 0:
        return -np.inf, float("nan")
    ll = -0.5 * s_logF - 0.5 * n_used * math.log(r_hat) - 0.5 * n_used * (1.0 + math.log(2 * math.pi))
    return float(ll), float(r_hat)


#: default search grids (hours): half-lives from 10 min to ~1 year, plus the random walk
DEFAULT_HALF_LIVES = (1 / 6, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 8760)
DEFAULT_LAMBDAS = tuple(10.0 ** np.arange(-6.0, 2.01, 0.5))


def fit_ou_kalman(times: np.ndarray, resid: np.ndarray, mu: Optional[float] = None,
                  half_lives: Sequence[float] = DEFAULT_HALF_LIVES,
                  lambdas: Sequence[float] = DEFAULT_LAMBDAS,
                  allow_random_walk: bool = True, refine: bool = True,
                  clip: Optional[float] = None) -> Tuple[TimestampedKalmanBias, Dict[str, float]]:
    """Maximum-likelihood OU (or random-walk) bias model on a training residual series.

    ``times`` must be non-decreasing (a chronological out-of-fold series).
    ``mu`` defaults to the series mean (canonical Delta^(0)).  A log-grid over
    (half-life, q/r) is searched, then refined by Nelder-Mead in log space.
    Returns the fitted filter (with p0 = stationary variance) and a dict of
    estimates.
    """
    times = np.asarray(times, dtype=float).ravel()
    resid = np.asarray(resid, dtype=float).ravel()
    if np.any(np.diff(times) < 0):
        raise ValueError("training residual times must be non-decreasing")
    if mu is None:
        mu = float(np.mean(resid))
    best = (-np.inf, None, None, None)
    thetas = [math.log(2.0) / h for h in half_lives] + ([0.0] if allow_random_walk else [])
    for th in thetas:
        for lam in lambdas:
            ll, rh = kalman_loglik(times, resid, mu, th, lam)
            if ll > best[0]:
                best = (ll, th, lam, rh)
    ll0, th0, lam0, r0 = best
    if refine and th0 is not None:
        try:
            from scipy.optimize import minimize

            if th0 > 0:
                def nll(z):
                    ll, _ = kalman_loglik(times, resid, mu, math.exp(z[0]), math.exp(z[1]))
                    return -ll if np.isfinite(ll) else 1e300
                res = minimize(nll, x0=[math.log(th0), math.log(lam0)], method="Nelder-Mead",
                               options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 400})
                if -res.fun > ll0:
                    th_r, lam_r = math.exp(res.x[0]), math.exp(res.x[1])
                    ll_r, r_r = kalman_loglik(times, resid, mu, th_r, lam_r)
                    if ll_r > ll0:
                        ll0, th0, lam0, r0 = ll_r, th_r, lam_r, r_r
            else:
                def nll1(z):
                    ll, _ = kalman_loglik(times, resid, mu, 0.0, math.exp(z[0]))
                    return -ll if np.isfinite(ll) else 1e300
                res = minimize(nll1, x0=[math.log(lam0)], method="Nelder-Mead",
                               options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 200})
                if -res.fun > ll0:
                    lam_r = math.exp(res.x[0])
                    ll_r, r_r = kalman_loglik(times, resid, mu, 0.0, lam_r)
                    if ll_r > ll0:
                        ll0, lam0, r0 = ll_r, lam_r, r_r
        except Exception:  # noqa: BLE001  (scipy missing: keep the grid optimum)
            pass
    q = lam0 * r0
    kf = TimestampedKalmanBias(mu=mu, theta=th0, q=q, r=r0, clip=clip,
                               p0_rw=float(np.var(resid)) if th0 == 0 else None)
    info = {"mu": mu, "theta": th0, "lambda": lam0, "q": q, "r": r0, "loglik": ll0,
            "half_life": kf.half_life, "n": int(len(resid)),
            "stationary_sd": math.sqrt(q / (2 * th0)) if th0 > 0 else float("inf")}
    return kf, info


# ---------------------------------------------------------------------------
# Model-free age baseline
# ---------------------------------------------------------------------------
class MeanRevertingPersistence:
    """Last returned value, relaxed towards the training mean as it ages.

    ``yhat(t) = mu + exp(-theta * age(t)) * (y_last - mu)``, age = t minus the
    sample time of the most recent returned value.  ``mu`` is the training-label
    mean and ``theta`` is fitted by least squares on consecutive training labels
    (the one-step-ahead error of this very predictor on the training series),
    i.e. the OU conditional mean given the last value.  ``theta = 0`` recovers
    plain persistence.
    """

    def __init__(self, mu: float = 0.0, theta: float = 0.0):
        self.mu = float(mu)
        self.theta = float(theta)

    @property
    def half_life(self) -> float:
        return math.log(2.0) / self.theta if self.theta > 0 else float("inf")

    def fit(self, times: np.ndarray, labels: np.ndarray,
            log_hl_bounds: Tuple[float, float] = (math.log(1 / 60), math.log(1e6))) -> "MeanRevertingPersistence":
        times = np.asarray(times, dtype=float).ravel()
        y = np.asarray(labels, dtype=float).ravel()
        self.mu = float(np.mean(y))
        if len(y) < 3:
            self.theta = 0.0
            return self
        d = np.diff(times)
        a = y[:-1] - self.mu
        b = y[1:] - self.mu

        def sse(log_hl):
            th = math.log(2.0) / math.exp(log_hl)
            return float(np.sum((b - np.exp(-th * d) * a) ** 2))

        from scipy.optimize import minimize_scalar
        grid = np.linspace(log_hl_bounds[0], log_hl_bounds[1], 61)
        vals = [sse(g) for g in grid]
        i = int(np.argmin(vals))
        lo = grid[max(0, i - 1)]
        hi = grid[min(len(grid) - 1, i + 1)]
        if hi > lo:
            res = minimize_scalar(sse, bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-4})
            log_hl = float(res.x) if res.fun <= vals[i] else float(grid[i])
        else:
            log_hl = float(grid[i])
        # theta -> 0 at the upper bound: report it as plain persistence
        self.theta = 0.0 if log_hl >= log_hl_bounds[1] - 1e-6 else math.log(2.0) / math.exp(log_hl)
        return self

    def predict(self, last_value: np.ndarray, age: np.ndarray) -> np.ndarray:
        last_value = np.asarray(last_value, dtype=float)
        age = np.asarray(age, dtype=float)
        w = np.exp(-self.theta * np.where(np.isfinite(age), age, np.inf))
        return self.mu + w * (last_value - self.mu)


# ---------------------------------------------------------------------------
# Online-adaptive EMA gains
# ---------------------------------------------------------------------------
class RollingAlphaEMA:
    """Training-calibrated EMA with alpha re-selected online.

    A bank of EMA states, one per grid value, is run over every returned
    residual.  Each state's one-step-ahead squared error is recorded; after
    each returned value the alpha whose mean squared error over the last
    ``window`` returned values is smallest is deployed (``window=None``: all
    errors so far, i.e. an expanding window).  The bank is warmed up on the
    training out-of-fold residual series (so the first deployment choice uses
    training errors only), and every state restarts from ``r0`` (Delta^(0))
    at the start of deployment, as the canonical EMA does.
    """

    def __init__(self, grid: Sequence[float] = CANON_ALPHA_GRID,
                 window: Optional[int] = 50, r0: float = 0.0,
                 clip: Optional[float] = None):
        self.grid = np.asarray(grid, dtype=float)
        self.window = None if window is None else int(window)
        self.r0 = float(r0)
        self.clip = None if clip is None else float(clip)
        self.states = np.full(len(self.grid), self.r0)
        self._err_hist: list = []          # list of arrays (n_grid,)
        self._sum = np.zeros(len(self.grid))
        self._n = 0
        self.selected = int(np.argmin(np.abs(self.grid - 0.5)))
        self.alpha_path: list = []

    def _push_error(self, e2: np.ndarray) -> None:
        self._err_hist.append(e2)
        self._sum += e2
        self._n += 1
        if self.window is not None and len(self._err_hist) > self.window:
            old = self._err_hist.pop(0)
            self._sum -= old
            self._n -= 1

    def observe(self, r: float) -> None:
        """Register one returned residual (in arrival order)."""
        e = float(r) - self.states
        self._push_error(e * e)
        self.states = self.grid * float(r) + (1.0 - self.grid) * self.states
        self.selected = int(np.argmin(self._sum / max(self._n, 1)))
        self.alpha_path.append(float(self.grid[self.selected]))

    def warm_up(self, train_resid: np.ndarray, r0: Optional[float] = None) -> "RollingAlphaEMA":
        r0 = float(np.mean(train_resid)) if r0 is None else float(r0)
        self.states = np.full(len(self.grid), r0)
        for r in np.asarray(train_resid, dtype=float):
            self.observe(r)
        self.alpha_path = []
        self.start_deployment(r0)
        return self

    def start_deployment(self, r0: Optional[float] = None) -> None:
        if r0 is not None:
            self.r0 = float(r0)
        self.states = np.full(len(self.grid), self.r0)

    @property
    def alpha(self) -> float:
        return float(self.grid[self.selected])

    def correction(self) -> float:
        c = float(self.states[self.selected])
        if self.clip is not None:
            c = float(np.clip(c, -self.clip, self.clip))
        return c


class TriggLeachEMA:
    """Adaptive-response-rate EMA (Trigg & Leach, 1967).

    After each returned residual with one-step-ahead error e:
        A <- beta e + (1 - beta) A ,  M <- beta |e| + (1 - beta) M ,
        alpha <- clip(|A| / M, lo, hi)  (used for the next update).
    """

    def __init__(self, beta: float = 0.2, lo: float = 0.05, hi: float = 0.95,
                 r0: float = 0.0, clip: Optional[float] = None):
        self.beta = float(beta)
        self.lo, self.hi = float(lo), float(hi)
        self.r0 = float(r0)
        self.clip = None if clip is None else float(clip)
        self.state = self.r0
        self.A = 0.0
        self.M = 0.0
        self.alpha = 0.5
        self.alpha_path: list = []

    def observe(self, r: float) -> None:
        e = float(r) - self.state
        self.state = self.alpha * float(r) + (1.0 - self.alpha) * self.state
        self.A = self.beta * e + (1.0 - self.beta) * self.A
        self.M = self.beta * abs(e) + (1.0 - self.beta) * self.M
        if self.M > 1e-12:
            self.alpha = float(np.clip(abs(self.A) / self.M, self.lo, self.hi))
        self.alpha_path.append(self.alpha)

    def warm_up(self, train_resid: np.ndarray, r0: Optional[float] = None) -> "TriggLeachEMA":
        r0 = float(np.mean(train_resid)) if r0 is None else float(r0)
        self.state = r0
        for r in np.asarray(train_resid, dtype=float):
            self.observe(r)
        self.alpha_path = []
        self.r0 = r0
        self.state = r0
        return self

    def correction(self) -> float:
        c = float(self.state)
        if self.clip is not None:
            c = float(np.clip(c, -self.clip, self.clip))
        return c


# ---------------------------------------------------------------------------
# Runs on the canonical fixed-delay stream (src = returned_source_index)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Constant-gain OU filter: the EMA whose correction decays with feedback age
# ---------------------------------------------------------------------------
class DecayingEMA:
    """Algorithm 1 with mean reversion: the OU Kalman with a fixed gain.

    Between returns the state relaxes towards ``mu`` with half-life
    ``half_life`` (clock time).  A residual ``r`` sampled at ``tau`` is folded in
    as ``state <- alpha r + (1 - alpha) [mu + exp(-theta dt) (state - mu)]``,
    ``dt`` = time since the previous folded sample; the correction at ``t`` is
    ``mu + exp(-theta (t - tau_last)) (state - mu)`` (``mu`` before any return).
    With ``half_life = inf`` every operation reduces to the canonical EMA
    (``apply_scheduled``) bit for bit.  Compared with ``TimestampedKalmanBias``
    only the gain schedule differs; compared with the EMA only the decay.
    """

    def __init__(self, alpha: float, half_life: float = np.inf, mu: float = 0.0,
                 clip: Optional[float] = None):
        self.alpha = float(alpha)
        self.half_life = float(half_life)
        self.mu = float(mu)
        self.clip = clip
        self.reset()

    @property
    def theta(self) -> float:
        return 0.0 if not np.isfinite(self.half_life) else math.log(2.0) / self.half_life

    def reset(self, state: Optional[float] = None) -> "DecayingEMA":
        self.state = self.mu if state is None else float(state)
        self.last_t: Optional[float] = None
        return self

    def _decayed(self, dt: float) -> float:
        if self.theta == 0.0:
            return self.state
        return self.mu + math.exp(-self.theta * max(dt, 0.0)) * (self.state - self.mu)

    def observe(self, sample_time: float, residual: float) -> None:
        prior = self.state if self.last_t is None else self._decayed(sample_time - self.last_t)
        self.state = self.alpha * float(residual) + (1.0 - self.alpha) * prior
        self.last_t = float(sample_time) if self.last_t is None else max(self.last_t, float(sample_time))

    def correction(self, t: float) -> float:
        c = self.state if self.last_t is None else self._decayed(t - self.last_t)
        if self.clip is not None:
            c = float(np.clip(c, -self.clip, self.clip))
        return c


def select_decaying_ema(times: np.ndarray, resid: np.ndarray,
                        alpha_grid: Sequence[float] = CANON_ALPHA_GRID,
                        half_lives: Sequence[float] = DEFAULT_HALF_LIVES,
                        max_abs_adjust_sigma: float = 18.0) -> Tuple[float, float, Dict[str, float]]:
    """Joint (alpha, half-life) selection on the canonical 70/30 split.

    Exactly the canonical alpha selection (arrc._select_ema_alpha: the holdout
    state starts at the mean of the first 70%, which is also ``mu`` here; the
    correction applied to holdout residual j is the state built from residuals
    up to j-1, now decayed over the time since residual j-1) with one more
    dimension.  ``half_life = inf`` is evaluated first with the canonical tie
    rule, and a finite half-life is taken only if it lowers the holdout MSE, so
    without a benefit the selection returns the canonical alpha-hat and inf.
    """
    t = np.asarray(times, dtype=float).ravel()
    r = np.asarray(resid, dtype=float).ravel()
    n = len(r)
    split = max(5, int(0.7 * n))
    if n - split < 3:
        return 0.3, np.inf, {"mse": float("nan"), "mse_inf": float("nan"), "alpha_inf": 0.3}
    val, tv = r[split:], t[split:]
    r0 = float(np.mean(r[:split]))
    sd = float(np.std(r[:split])) if split > 1 else 0.0
    clip = max_abs_adjust_sigma * sd if sd > 0 and max_abs_adjust_sigma > 0 else None
    alphas = np.asarray(alpha_grid, dtype=float)
    hls = [np.inf] + [float(h) for h in half_lives]
    thetas = np.array([0.0] + [math.log(2.0) / h for h in hls[1:]])
    dts = np.diff(tv, prepend=tv[0])                 # dts[0] unused: the holdout starts at mu
    keep = (thetas == 0.0)[:, None]                  # theta = 0 rows: no decay arithmetic at all
    st = np.full((len(thetas), len(alphas)), r0)     # all (half-life, alpha) pairs at once
    sse = np.zeros_like(st)
    one_minus = 1.0 - alphas
    for j in range(len(val)):
        if j > 0:
            dec = np.exp(-thetas * dts[j])[:, None]
            st = np.where(keep, st, r0 + dec * (st - r0))
        adj = st if clip is None else np.clip(st, -clip, clip)
        e = val[j] - adj
        sse += e * e
        st = alphas * val[j] + one_minus * st
    mse = sse / len(val)
    best_i = int(np.argmin(mse[0]))                  # first minimum = canonical tie rule
    best = (float(alphas[best_i]), np.inf, float(mse[0, best_i]))
    for k in range(1, len(hls)):
        i = int(np.argmin(mse[k]))
        if mse[k, i] < best[2]:
            best = (float(alphas[i]), hls[k], float(mse[k, i]))
    return best[0], best[1], {"mse": best[2], "mse_inf": float(mse[0, best_i]),
                              "alpha_inf": float(alphas[best_i])}


def select_kalman_mse(times: np.ndarray, resid: np.ndarray,
                      half_lives: Sequence[float] = DEFAULT_HALF_LIVES,
                      lambdas: Sequence[float] = DEFAULT_LAMBDAS,
                      allow_random_walk: bool = True,
                      max_abs_adjust_sigma: float = 18.0) -> Tuple[float, float, Dict[str, float]]:
    """(half-life, lambda = q/r) of the OU Kalman chosen like alpha-hat, by holdout MSE.

    Same protocol as the canonical alpha selection: 70/30 split of the OOF
    residual series, ``mu`` = mean of the first 70%, the filter starts the
    holdout from its prior (mean mu, stationary variance; diffuse for the
    random walk) and each holdout residual is predicted from the results
    before it (decayed over the elapsed time).  The conditional mean depends
    on q and r only through lambda, so r = 1 here.  Separates the criterion
    (prediction vs likelihood) from the model: compare with fit_ou_kalman (ML)
    and with select_decaying_ema (same criterion, gain held fixed).
    Returns (half_life [inf = random walk], lambda, info).
    """
    t = np.asarray(times, dtype=float).ravel()
    r = np.asarray(resid, dtype=float).ravel()
    n = len(r)
    split = max(5, int(0.7 * n))
    if n - split < 3:
        return np.inf, 1.0, {"mse": float("nan")}
    val, tv = r[split:], t[split:]
    mu = float(np.mean(r[:split]))
    sd = float(np.std(r[:split])) if split > 1 else 0.0
    clip = max_abs_adjust_sigma * sd if sd > 0 and max_abs_adjust_sigma > 0 else None
    hls = ([np.inf] if allow_random_walk else []) + [float(h) for h in half_lives]
    th = np.array([0.0 if not np.isfinite(h) else math.log(2.0) / h for h in hls])[:, None]
    lam = np.asarray(lambdas, dtype=float)[None, :]
    shape = (len(hls), len(lambdas))
    is_rw = np.broadcast_to(th == 0.0, shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(is_rw, 1e6, lam / (2.0 * np.where(th > 0, th, 1.0)))
    m = np.full(shape, mu)
    sse = np.zeros(shape)
    for j in range(len(val)):
        if j > 0:
            dt = tv[j] - tv[j - 1]
            if dt > 0:
                phi = np.exp(-th * dt)
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = np.where(is_rw, lam * dt, lam * (-np.expm1(-2.0 * th * dt)) / (2.0 * np.where(th > 0, th, 1.0)))
                m = mu + phi * (m - mu)
                P = phi * phi * P + w
        adj = m if clip is None else np.clip(m, -clip, clip)
        e = val[j] - adj
        sse += e * e
        F = P + 1.0
        m = m + (P / F) * (val[j] - m)
        P = P / F
    mse = sse / len(val)
    i, k = np.unravel_index(int(np.argmin(mse)), shape)
    return float(hls[i]), float(lambdas[k]), {"mse": float(mse[i, k]), "mu_sel": mu}


def run_decaying_ema_scheduled(rule: DecayingEMA, y_base: np.ndarray, y_obs: np.ndarray,
                               src: np.ndarray, times: np.ndarray) -> np.ndarray:
    """base + DecayingEMA on the canonical fixed-delay stream (as run_online_scheduled)."""
    y_base = np.asarray(y_base, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    src = np.asarray(src, dtype=int)
    times = np.asarray(times, dtype=float)
    out = np.empty(len(y_base))
    last_src = -1
    for t in range(len(y_base)):
        s = int(src[t])
        if s >= 0 and s != last_src:
            rule.observe(times[s], float(y_obs[s] - y_base[s]))
            last_src = s
        out[t] = y_base[t] + rule.correction(times[t])
    return out


def feedback_age(src: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Age of the newest returned value at each step (inf before the first return)."""
    src = np.asarray(src, dtype=int)
    times = np.asarray(times, dtype=float)
    age = np.full(len(src), np.inf)
    have = src >= 0
    age[have] = times[have] - times[src[have]]
    return age


def run_kalman_scheduled(kf: TimestampedKalmanBias, y_base: np.ndarray, y_obs: np.ndarray,
                         src: np.ndarray, times: np.ndarray) -> np.ndarray:
    """base + Kalman correction on a fixed-delay stream (in-order arrival).

    ``src[t]`` is the canonical index of the newest returned laboratory sample
    at step t (sparse_lab.returned_source_index); its residual
    ``y_obs[s] - y_base[s]`` is read only once it has returned.
    """
    y_base = np.asarray(y_base, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    src = np.asarray(src, dtype=int)
    times = np.asarray(times, dtype=float)
    lab = np.unique(src[src >= 0])                 # returned samples, in time order
    pos = np.full(len(y_base), -1)
    if len(lab):
        mf, _ = kf.filter_series(times[lab], y_obs[lab] - y_base[lab])
        idx = np.searchsorted(lab, src)            # position of src[t] in lab
        have = src >= 0
        pos[have] = idx[have]
    out = np.empty(len(y_base))
    for t in range(len(y_base)):
        if pos[t] < 0:
            m = kf.mu
        else:
            s = lab[pos[t]]
            phi, _ = _ou_transition(kf.theta, kf.q, times[t] - times[s])
            m = kf.mu + phi * (mf[pos[t]] - kf.mu)
        if kf.clip is not None:
            m = float(np.clip(m, -kf.clip, kf.clip))
        out[t] = y_base[t] + m
    return out


def run_mr_persistence_scheduled(mr: MeanRevertingPersistence, y_obs: np.ndarray, src: np.ndarray,
                                 times: np.ndarray, prior_value: float,
                                 prior_age: float = np.inf) -> np.ndarray:
    """Mean-reverting persistence on a fixed-delay stream.

    Before the first return the prior (last training label) is used, aged by
    ``prior_age`` (inf -> the training mean), mirroring
    sparse_lab.sparse_persistence's ``prior_lab_value``.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    src = np.asarray(src, dtype=int)
    have = src >= 0
    last = np.where(have, y_obs[np.clip(src, 0, None)], float(prior_value))
    age = feedback_age(src, times)
    age[~have] = prior_age
    return mr.predict(last, age)


def run_online_scheduled(rule, y_base: np.ndarray, y_obs: np.ndarray, src: np.ndarray) -> np.ndarray:
    """base + an online rule with ``observe``/``correction`` (RollingAlphaEMA, TriggLeachEMA).

    Mirrors the gain-mode loop of RecursiveResidualCorrector.apply_scheduled:
    a residual is registered once, when its source index first appears.
    """
    y_base = np.asarray(y_base, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    src = np.asarray(src, dtype=int)
    out = np.empty(len(y_base))
    last_src = -1
    for t in range(len(y_base)):
        s = int(src[t])
        if s >= 0 and s != last_src:
            rule.observe(float(y_obs[s] - y_base[s]))
            last_src = s
        out[t] = y_base[t] + rule.correction()
    return out


def ema_stream(query_times: np.ndarray, sample_times: np.ndarray, resid: np.ndarray,
               arrival_times: np.ndarray, alpha: float, r0: float, order: str = "arrival",
               clip: Optional[float] = None, half_life: float = np.inf,
               mu: Optional[float] = None) -> np.ndarray:
    """Constant-gain EMA correction at each query time under arbitrary delays.

    ``order="arrival"``: Algorithm 1 as written -- results are folded into the
    state in the order they arrive (a late result is applied when it arrives,
    after any newer one).  ``order="sample"``: the state is the EMA over the
    arrived results sorted by sampling time (recomputed when a late result
    arrives), i.e. the corrector that processes results by sampling time.
    With in-order arrival the two coincide.  A result is used at query time t
    iff ``arrival_times[i] <= t`` (inclusive: with zero delay a result informs
    the prediction at its own sampling time -- guard with
    ``arrival = max(arrival, sample + eps)`` where that would self-score).
    Returns the correction (add it to the base).

    ``half_life`` < inf gives the decaying EMA (DecayingEMA, the constant-gain
    OU filter): between results the state relaxes towards ``mu`` (default
    ``r0``), the prior of each fold is decayed over the time since the newest
    folded sample, and the correction at t is decayed over the age of the
    newest arrived sample.  In arrival order a late result (sampled before the
    newest folded one) is folded without decay.  ``half_life = inf`` is the
    plain EMA, bit for bit.
    """
    qt = np.asarray(query_times, dtype=float).ravel()
    st = np.asarray(sample_times, dtype=float).ravel()
    ev = np.asarray(resid, dtype=float).ravel()
    at = np.asarray(arrival_times, dtype=float).ravel()
    if order not in ("arrival", "sample"):
        raise ValueError("order must be 'arrival' or 'sample'")
    theta = 0.0 if not np.isfinite(half_life) else math.log(2.0) / float(half_life)
    m = float(r0) if mu is None else float(mu)

    def decay(x, dt):
        return x if theta == 0.0 else m + math.exp(-theta * max(dt, 0.0)) * (x - m)

    order_q = np.argsort(qt, kind="stable")
    order_a = np.lexsort((st, at))                 # by arrival, ties by sample time
    out = np.empty(len(qt))
    state = float(r0)
    t_state = None                                 # newest folded sample time
    arrived_t: list = []
    arrived_e: list = []
    states: list = []                              # EMA state after each arrived result (sample order)
    k = 0
    for qi in order_q:
        t = qt[qi]
        while k < len(order_a) and at[order_a[k]] <= t:
            i = order_a[k]
            if order == "arrival":
                prior = state if t_state is None else decay(state, st[i] - t_state)
                state = alpha * ev[i] + (1.0 - alpha) * prior
                t_state = st[i] if t_state is None else max(t_state, st[i])
            else:
                j = bisect.bisect_right(arrived_t, st[i])
                arrived_t.insert(j, st[i])
                arrived_e.insert(j, ev[i])
                s = float(r0) if j == 0 else states[j - 1]
                del states[j:]
                for jj in range(j, len(arrived_e)):
                    prior = s if jj == 0 else decay(s, arrived_t[jj] - arrived_t[jj - 1])
                    s = alpha * arrived_e[jj] + (1.0 - alpha) * prior
                    states.append(s)
                state = states[-1]
                t_state = arrived_t[-1]
            k += 1
        c = state if t_state is None else decay(state, t - t_state)
        if clip is not None:
            c = float(np.clip(c, -clip, clip))
        out[qi] = c
    return out


__all__ = [
    "CANON_ALPHA_GRID",
    "ema_stream",
    "TimestampedKalmanBias",
    "kalman_loglik",
    "fit_ou_kalman",
    "MeanRevertingPersistence",
    "RollingAlphaEMA",
    "TriggLeachEMA",
    "DecayingEMA",
    "select_decaying_ema",
    "select_kalman_mse",
    "run_decaying_ema_scheduled",
    "feedback_age",
    "run_kalman_scheduled",
    "run_mr_persistence_scheduled",
    "run_online_scheduled",
]
