"""Adaptive Recursive Residual Correction (ARRC).

Causal residual corrector for soft sensors operating under delayed
lab feedback. Extends the OBL (Online Bias Learning) formulation of
Qin et al. (2021, *Computers and Chemical Engineering*) to a family
of seven update rules with an adaptive smoothing-coefficient
selection.

Relation to Qin's OBL (eq. 8, p.9):

    d_hat <- d_hat + K (y - y_hat),        K = 1/(n + 1)

Read literally, K is a *decreasing* gain: after i returned assays it is
1/(i+1), so d_hat is the running mean of the residuals and the estimator
stops moving.  That is the `qin_obl` mode here.  Qin then *tunes* K on the
training set and reports a constant 0.83 (PLS) / 0.74 (LARS), which is a
constant-gain exponentially weighted average -- the `ema` mode here, with
alpha = K.  Qin calls this out: "The OBL is analogous to an exponentially
weighted moving average (EWMA), except that the sampling interval is
irregular."  `ema_adaptive` replaces Qin's manual tuning of that constant
with a temporal cross-validation on the training residuals.

One step of the recursion is one *returned laboratory value*, not one
clock hour.  On Dow that is a real assay every ~6 h (see `dow_events`).

This module is the primary algorithmic contribution accompanying the
paper. The corrector is *base-model agnostic*: any offline regressor
(Ridge, HistGBDT, KSF-Net, PatchTST, TSMixer, iTransformer, ...) can
sit in front of it. See the manuscript Section 3 for the exact
formulation and the empirical role of each update rule.

Public API:
  - RecursiveResidualCorrector

This file was extracted from `ksf_net.py` on the `publish-cep-2026`
branch (2026-05-01) so that the ARRC contribution is locatable
without reading through the KSF-Net internals. The class is
re-exported from `ksf_net` for backward compatibility with the 30+
runner scripts that import it under the old path.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class RecursiveResidualCorrector:
    """Causal residual corrector for delayed lab feedback.

    At deployment with delay k, the correction at time t uses only
    base residuals strictly older than t-k:
      r_{t-k} = y_obs_{t-k} - y_base_{t-k}
      adj_t   = f({r_{t-k}, r_{t-k-1}, ...})  according to mode
      y_corr_t = y_base_t + adj_t

    Seven update modes:
      - ar1:          standard least-squares AR(1) on residual series
      - ar1_huber:    robust AR(1) fit + clipped delayed-feedback residuals
      - naive:        adj_t = r_{t-k} (no smoothing; phi=1, intercept=0)
      - ema:          exponential moving average with fixed alpha
      - ema_adaptive: ema with alpha selected via temporal CV on training residuals
      - mean_bias:    constant offset equal to training residual mean
      - qin_obl:      Qin et al. (2021) eq.(8) read literally, K = 1/(n+1);
                      a decreasing gain, i.e. the running mean of the returned
                      residuals.  `naive` is the K=1 end of the same family and
                      `mean_bias` its offline limit.

    The recursion is closed through BASE residuals at deployment, not
    post-correction residuals. This matches the OBL formulation of Qin
    et al. (2021) and the training-time forward simulation in
    `_select_ema_alpha`. Using the post-correction residual instead made the
    recursion converge to half the bias (fixed on 2026-04-29).
    """

    VALID_MODES = {"ar1", "ar1_huber", "naive", "ema", "ema_adaptive", "mean_bias", "qin_obl"}
    #: modes driven by a gain applied to the newest returned residual
    _GAIN_MODES = ("ema", "ema_adaptive", "qin_obl")

    def __init__(
        self,
        phi_clip: float = 0.95,
        max_abs_adjust_sigma: float = 3.0,
        mode: str = "ar1",
        huber_delta: float = 2.0,
        ema_alpha: float = 0.3,
        qin_prior_count: int = 1,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported recursive mode: {mode}")
        self.phi_clip = float(phi_clip)
        self.max_abs_adjust_sigma = float(max_abs_adjust_sigma)
        self.mode = str(mode)
        self.huber_delta = float(huber_delta)
        self.ema_alpha = float(np.clip(ema_alpha, 0.0, 1.0))
        #: weight given to the training-residual mean that seeds `qin_obl`
        self.qin_prior_count = max(1, int(qin_prior_count))
        self.phi_ = 0.0
        self.intercept_ = 0.0
        self.r0_ = 0.0
        self.resid_std_ = 0.0

    def _gain(self, n_updates: int) -> float:
        """Weight on the newest returned residual after `n_updates` prior ones."""
        if self.mode == "qin_obl":
            return 1.0 / (n_updates + self.qin_prior_count + 1.0)
        return self.ema_alpha

    def _robust_scale(self, residual: np.ndarray) -> float:
        if residual.size == 0:
            return 0.0
        mad = float(np.median(np.abs(residual - np.median(residual))))
        if mad < 1e-12:
            return float(np.std(residual))
        return float(1.4826 * mad)

    def _huber_weights(self, residual: np.ndarray, scale: float) -> np.ndarray:
        if scale <= 1e-12:
            return np.ones_like(residual, dtype=float)
        cutoff = max(1e-12, self.huber_delta * scale)
        abs_res = np.abs(residual)
        w = np.ones_like(abs_res, dtype=float)
        heavy = abs_res > cutoff
        if np.any(heavy):
            w[heavy] = cutoff / abs_res[heavy]
        return w

    def _fit_huber_ar1(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        # Robust weighted least squares for y_t = intercept + phi * x_t.
        X = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        for _ in range(20):
            residual = y - X @ beta
            scale = self._robust_scale(residual)
            weights = self._huber_weights(residual, scale)
            W = np.sqrt(weights)
            Xw = X * W[:, None]
            yw = y * W
            beta_new = np.linalg.lstsq(Xw, yw, rcond=None)[0]
            if np.max(np.abs(beta_new - beta)) < 1e-8:
                beta = beta_new
                break
            beta = beta_new
        intercept = float(beta[0])
        phi = float(np.clip(beta[1], -self.phi_clip, self.phi_clip))
        # Keep intercept consistent with clipped phi.
        fitted = phi * x
        residual = y - fitted
        weights = self._huber_weights(residual, self._robust_scale(residual))
        denom = float(np.sum(weights))
        if denom > 1e-12:
            intercept = float(np.sum(weights * residual) / denom)
        return phi, intercept

    def fit(self, y_true: np.ndarray, y_base_pred: np.ndarray) -> "RecursiveResidualCorrector":
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_base_pred = np.asarray(y_base_pred, dtype=float).ravel()
        residual = y_true - y_base_pred
        self.r0_ = float(np.mean(residual)) if len(residual) else 0.0
        self.resid_std_ = float(np.std(residual)) if len(residual) else 0.0

        if len(residual) < 2:
            self.phi_ = 0.0
            self.intercept_ = self.r0_
            return self

        # Baseline modes: set phi/intercept directly, skip AR fitting.
        if self.mode == "naive":
            self.phi_ = 1.0
            self.intercept_ = 0.0
            return self
        if self.mode == "mean_bias":
            self.phi_ = 0.0
            self.intercept_ = self.r0_
            return self
        if self.mode == "ema":
            self.phi_ = 0.0
            self.intercept_ = 0.0
            return self
        if self.mode == "ema_adaptive":
            self.phi_ = 0.0
            self.intercept_ = 0.0
            self.ema_alpha = self._select_ema_alpha(residual)
            return self
        if self.mode == "qin_obl":
            # Nothing to tune: the gain schedule K = 1/(n+1) is fixed by eq.(8).
            # r0_ (the training residual mean) seeds d_hat with weight
            # `qin_prior_count`, so the first returned assay carries gain 1/2.
            self.phi_ = 0.0
            self.intercept_ = 0.0
            return self

        x = residual[:-1]
        y = residual[1:]
        if self.mode == "ar1_huber":
            phi, intercept = self._fit_huber_ar1(x, y)
        else:
            denom = float(np.dot(x, x))
            if denom < 1e-12:
                phi = 0.0
            else:
                phi = float(np.dot(x, y) / denom)
            phi = float(np.clip(phi, -self.phi_clip, self.phi_clip))
            intercept = float(np.mean(y - phi * x))

        self.phi_ = phi
        self.intercept_ = intercept
        return self

    def _select_ema_alpha(
        self, residual: np.ndarray, candidates: Optional[list] = None
    ) -> float:
        """Select the EMA gain by temporal cross-validation on training residuals.

        Splits the residual series into a 70% fit / 30% validation portion and
        simulates the correction under the deployment feedback rule -- the
        adjustment applied at step i is the state built from residuals up to
        i-1 -- returning the alpha that minimises validation MSE.

        A step is one *returned laboratory value*, so the simulated feedback is
        exactly as stale as the deployed feedback.  Before 2026-07-10 this was
        circular on Dow: the interpolation-detection bug left the training
        residual series on a one-hour grid, so alpha was tuned against feedback
        that was an hour old and, unsurprisingly, saturated at the top of the
        grid.  With the assays recovered, one step is a real assay (~6 h).
        """
        if candidates is None:
            # Grid extended 2026-06-27: the selector previously
            # top-coded at 0.7, the upper edge, so "saturates at 0.70" could not
            # be distinguished from a truncated optimum. 0.8/0.9/0.95 added to
            # give the responsive end headroom. 1.0 is deliberately EXCLUDED:
            # alpha=1.0 makes the EMA update (_apply_ema / apply_scheduled)
            # collapse to ema_state = r_s, i.e. the "naive" last-residual rule,
            # which is already a distinct member of the six-rule family. Cap at
            # 0.95 to keep adaptive-EMA distinct from naive.
            candidates = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
        n = len(residual)
        split = max(5, int(0.7 * n))
        if n - split < 3:
            return float(self.ema_alpha)  # fallback: use the default

        val_residuals = residual[split:]
        r0 = float(np.mean(residual[:split]))
        resid_std = float(np.std(residual[:split])) if split > 1 else 0.0
        clip = self.max_abs_adjust_sigma * resid_std if resid_std > 0 and self.max_abs_adjust_sigma > 0 else None

        best_alpha, best_mse = self.ema_alpha, float("inf")
        for alpha in candidates:
            ema_state = r0
            mse_sum = 0.0
            for i, r in enumerate(val_residuals):
                adj = ema_state
                if clip is not None:
                    adj = float(np.clip(adj, -clip, clip))
                err = r - adj  # residual after correction
                mse_sum += err * err
                ema_state = alpha * r + (1.0 - alpha) * ema_state
            mse = mse_sum / len(val_residuals)
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        return float(best_alpha)

    def _apply_ema(
        self,
        y_base_pred: np.ndarray,
        y_observed_for_update: Optional[np.ndarray],
        feedback_delay: int,
    ) -> np.ndarray:
        """Gain-driven apply: running average of observed residuals.

        `ema` / `ema_adaptive` use a constant gain; `qin_obl` uses Qin's
        decreasing K = 1/(n+1), which makes the state the running mean.
        """
        k = max(1, int(feedback_delay))
        clip = None
        if self.resid_std_ > 0 and self.max_abs_adjust_sigma > 0:
            clip = self.max_abs_adjust_sigma * self.resid_std_

        y_corr = np.empty_like(y_base_pred)
        residual_hist = np.zeros_like(y_base_pred, dtype=float)
        ema_state = float(self.r0_)
        n_updates = 0

        for t, yb in enumerate(y_base_pred):
            if y_observed_for_update is not None:
                fb_idx = t - k
                if fb_idx >= 0:
                    alpha = self._gain(n_updates)
                    ema_state = alpha * float(residual_hist[fb_idx]) + (1.0 - alpha) * ema_state
                    n_updates += 1

            adj = ema_state
            if clip is not None:
                adj = float(np.clip(adj, -clip, clip))
            y_corr[t] = yb + adj

            if y_observed_for_update is not None:
                # Use BASE residual, not post-correction. This matches the
                # training-time forward simulation in `_select_ema_alpha`
                # and the OBL formulation of Qin et al. (2021).
                # Bug fix 2026-04-29: previously used y_obs - y_corr, which
                # made the recursion converge to half the true bias (the
                # base residual is the input, see the class docstring).
                residual_hist[t] = float(y_observed_for_update[t] - yb)
            else:
                residual_hist[t] = float(adj)
        return y_corr

    def apply(
        self,
        y_base_pred: np.ndarray,
        y_observed_for_update: Optional[np.ndarray] = None,
        feedback_delay: int = 1,
    ) -> np.ndarray:
        """Apply recursive correction.

        If y_observed_for_update is provided, update residual state causally
        using delayed feedback y_{t-k} with feedback_delay=k.
        """
        y_base_pred = np.asarray(y_base_pred, dtype=float).ravel()
        if y_observed_for_update is not None:
            y_observed_for_update = np.asarray(y_observed_for_update, dtype=float).ravel()
            if len(y_observed_for_update) != len(y_base_pred):
                raise ValueError("y_observed_for_update length must match y_base_pred length")

        if self.mode in self._GAIN_MODES:
            return self._apply_ema(y_base_pred, y_observed_for_update, feedback_delay)

        k = max(1, int(feedback_delay))

        y_corr = np.empty_like(y_base_pred)
        residual_hist = np.zeros_like(y_base_pred, dtype=float)
        r_prev = float(self.r0_)
        clip = None
        feedback_clip = None
        if self.resid_std_ > 0 and self.max_abs_adjust_sigma > 0:
            clip = self.max_abs_adjust_sigma * self.resid_std_
        if self.mode == "ar1_huber" and self.resid_std_ > 0 and self.huber_delta > 0:
            feedback_clip = self.huber_delta * self.resid_std_

        for t, yb in enumerate(y_base_pred):
            # Before predicting t, only feedback up to t-k is available.
            if y_observed_for_update is not None:
                fb_idx = t - k
                if fb_idx >= 0:
                    r_prev = float(residual_hist[fb_idx])

            adj = self.intercept_ + self.phi_ * r_prev
            if clip is not None:
                adj = float(np.clip(adj, -clip, clip))
            y_corr[t] = yb + adj

            if y_observed_for_update is not None:
                # Use BASE residual, not post-correction. Matches OBL
                # (Qin et al. 2021). Bug fix 2026-04-29: previously used
                # y_obs - y_corr, causing convergence to ~half the true
                # bias for AR(1)/naive modes (mean_bias unaffected since
                # phi=0 bypasses the recursion). The base residual is the
                # input of the recursion (class docstring).
                observed_res = float(y_observed_for_update[t] - yb)
                if feedback_clip is not None:
                    observed_res = float(np.clip(observed_res, -feedback_clip, feedback_clip))
                residual_hist[t] = observed_res
            else:
                residual_hist[t] = float(adj)
            # Propagate internal state; delayed true feedback (if any) can override
            # this at the next step via fb_idx.
            r_prev = float(adj)
        return y_corr

    def apply_scheduled(
        self,
        y_base_pred: np.ndarray,
        y_observed_for_update: Optional[np.ndarray],
        feedback_index: np.ndarray,
    ) -> np.ndarray:
        """Apply correction with an explicit per-step feedback source index.

        `feedback_index[t] = s` is the index of the most recent laboratory
        sample whose result has *returned* by time t (i.e. s is a lab-sample
        time and s + D <= t), or -1 if no lab value is available yet. The
        BASE residual r_s = y_obs[s] - y_base[s] informs the correction at t
        (same base-residual convention as `apply`; see the 2026-04-29 bug
        fix note above).

        This generalises `apply` (uniform delay k, where s = t - k) to the
        sparse / irregular laboratory schedules used in the FCC sparse-lab
        reconstruction. The uniform case is recovered EXACTLY by
        `feedback_index = np.arange(n) - k` (asserted in
        tests/test_sparse_lab.py). Between lab returns the feedback index is
        constant, so the correction holds its last state (zero-order hold on
        the residual), matching deployment where no new lab value has
        arrived.

        Only entries of `y_observed_for_update` at returned lab times are
        ever read, so no future / unlabelled target leaks into the
        correction.
        """
        y_base_pred = np.asarray(y_base_pred, dtype=float).ravel()
        n = len(y_base_pred)
        feedback_index = np.asarray(feedback_index, dtype=int).ravel()
        if len(feedback_index) != n:
            raise ValueError("feedback_index length must match y_base_pred length")
        obs = None
        if y_observed_for_update is not None:
            obs = np.asarray(y_observed_for_update, dtype=float).ravel()
            if len(obs) != n:
                raise ValueError("y_observed_for_update length must match y_base_pred length")

        clip = None
        if self.resid_std_ > 0 and self.max_abs_adjust_sigma > 0:
            clip = self.max_abs_adjust_sigma * self.resid_std_

        y_corr = np.empty_like(y_base_pred)

        if self.mode in self._GAIN_MODES:
            ema_state = float(self.r0_)
            last_src = -1
            n_updates = 0
            for t in range(n):
                if obs is not None:
                    s = int(feedback_index[t])
                    if s >= 0 and s != last_src:
                        r_s = float(obs[s] - y_base_pred[s])
                        alpha = self._gain(n_updates)
                        ema_state = alpha * r_s + (1.0 - alpha) * ema_state
                        last_src = s
                        n_updates += 1
                adj = ema_state
                if clip is not None:
                    adj = float(np.clip(adj, -clip, clip))
                y_corr[t] = y_base_pred[t] + adj
            return y_corr

        feedback_clip = None
        if self.mode == "ar1_huber" and self.resid_std_ > 0 and self.huber_delta > 0:
            feedback_clip = self.huber_delta * self.resid_std_

        r_prev = float(self.r0_)
        for t in range(n):
            if obs is not None:
                s = int(feedback_index[t])
                if s >= 0:
                    observed_res = float(obs[s] - y_base_pred[s])
                    if feedback_clip is not None:
                        observed_res = float(np.clip(observed_res, -feedback_clip, feedback_clip))
                    r_prev = observed_res
            adj = self.intercept_ + self.phi_ * r_prev
            if clip is not None:
                adj = float(np.clip(adj, -clip, clip))
            y_corr[t] = y_base_pred[t] + adj
            r_prev = float(adj)
        return y_corr


__all__ = ["RecursiveResidualCorrector"]
