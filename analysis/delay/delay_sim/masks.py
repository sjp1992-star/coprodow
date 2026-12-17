"""Non-random laboratory masks (FCC only).

Both mechanisms keep the expected retention equal to the Bernoulli mask they
replace, so each can be compared with the released random mask at the same
retention.

clustered   two-state (hidden) Markov mask: the laboratory alternates between
            available and unavailable periods with geometric durations (mean
            outage `mean_off_h`, long-run outage share `off_frac`); while
            available, each 10-min step is sampled with probability
            r / (realised share of available time).  Missing labels therefore come in bursts.
tilted      process-dependent: the sampling probability of step t is
            min(1, c * exp(beta * z_t)), with z_t the standardised target of
            the stream and c set so that the mean probability equals r.
            beta < 0: labels go missing more often when the target is high
            (missing not at random).  `zkind="change"` tilts by the 1-h absolute
            change of the target instead (denser sampling in transients when
            beta > 0).
"""
from __future__ import annotations

import numpy as np


def outage_mask(n: int, r: float, off_frac: float, mean_off_h: float, seed: int,
                steps_per_hour: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng([int(seed), 6011])
    T_off = mean_off_h * steps_per_hour
    T_on = T_off * (1.0 - off_frac) / off_frac
    on = np.zeros(n, dtype=bool)
    t = 0
    state_on = rng.uniform() > off_frac            # stationary start
    while t < n:
        mean = T_on if state_on else T_off
        L = int(rng.geometric(1.0 / mean))
        if state_on:
            on[t:t + L] = True
        t += L
        state_on = not state_on
    # condition on the realised outage share so that the expected retention of
    # THIS stream equals r (a 72-day stream holds only ~36 outages of 48 h)
    p_in = r / max(on.mean(), 1e-9)
    if p_in > 1:
        raise ValueError("retention too high for the realised outage share")
    m = on & (rng.uniform(size=n) < p_in)
    if not m.any():
        m[int(rng.integers(0, n))] = True
    return m


def _solve_scale(w: np.ndarray, r: float) -> float:
    lo, hi = 0.0, 1.0 / float(np.min(w))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(np.minimum(1.0, mid * w)) < r:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tilted_mask(y: np.ndarray, r: float, beta: float, seed: int, zkind: str = "level",
                steps_per_hour: int = 6) -> np.ndarray:
    y = np.asarray(y, float)
    if zkind == "level":
        z = (y - y.mean()) / y.std()
    elif zkind == "change":
        k = int(steps_per_hour)
        d = np.abs(y - np.r_[np.full(k, y[0]), y[:-k]])
        z = (d - d.mean()) / d.std()
    else:
        raise ValueError(zkind)
    w = np.exp(beta * z)
    c = _solve_scale(w, r)
    p = np.minimum(1.0, c * w)
    rng = np.random.default_rng([int(seed), 6012])
    m = rng.uniform(size=len(y)) < p
    if not m.any():
        m[int(rng.integers(0, len(y)))] = True
    return m


MECHANISMS = {
    # name: (kind, kwargs): 2 mechanisms x 2 strengths
    "clustered_off12h": ("outage", dict(off_frac=0.25, mean_off_h=12.0)),
    "clustered_off48h": ("outage", dict(off_frac=0.25, mean_off_h=48.0)),
    "mnar_high_b0.5": ("tilted", dict(beta=-0.5, zkind="level")),
    "mnar_high_b1.0": ("tilted", dict(beta=-1.0, zkind="level")),
    # extra, feedback channel only: denser sampling in transients (as observed on Dow)
    "transient_b1.0": ("tilted", dict(beta=1.0, zkind="change")),
}


def make_mask(mech: str, n: int, r: float, seed: int, y: np.ndarray) -> np.ndarray:
    kind, kw = MECHANISMS[mech]
    if kind == "outage":
        return outage_mask(n, r, seed=seed, **kw)
    return tilted_mask(y, r, seed=seed, **kw)
