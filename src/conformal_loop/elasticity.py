"""Elasticity-aware conformal wrapper with Rademacher probing and instability alarm.

Instead of attempting to estimate the unidentifiable global Total Variation supremum ``L``
from arXiv:2611.05277 using noisy binary ``0/1`` coverage outcomes, this wrapper applies
small symmetric Rademacher threshold perturbations:

    q_deployed_t = max(0.0, q_target_t + eps * Z_t),   Z_t in {-1, +1}

and estimates the directly observable local continuous score-response elasticity
``beta = dE[S_t] / dq_t`` using causal residual differencing to cancel slow exogenous drift:

    tilde_S_t = S_t - mu_prev_t
    delta_t   = q_deployed_t - q_target_t
    beta_hat  = sum(delta_i * tilde_S_i) / sum(delta_i^2)

Using ``delta_i`` (rather than nominal ``eps * Z_i``) avoids bias when ``q_target < eps``
clips negative perturbations at ``0.0``. Analytical heteroskedasticity-robust SE and
rolling 95% confidence intervals drive a conservative ``beta_ci_low >= 1.0`` runaway
feedback alarm.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from conformal_loop.methods import ACI, BaseOnlineMethod, OnlineMethod


class ElasticityAwareCP(BaseOnlineMethod):
    """Wraps any ``OnlineMethod`` with an online Rademacher elasticity probe and alarm."""

    def __init__(
        self,
        base: OnlineMethod | Callable[[], OnlineMethod] | None = None,
        eps: float = 0.25,
        probe_window: int = 400,
        baseline_window: int = 25,
        min_samples: int = 120,
        z_crit: float = 1.96,
        confirm_steps: int = 20,
        alarm_threshold: float = 1.0,
        safe_mode: str = "warn_only",
        damp_factor: float = 0.1,
        delta_min: float = 0.15,
        max_beta_comp: float = 0.85,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        if eps <= 0.0:
            raise ValueError(f"eps must be strictly positive, got {eps}")
        if safe_mode not in {"warn_only", "damp", "compensate"}:
            msg = f"safe_mode must be 'warn_only', 'damp', or 'compensate', got {safe_mode!r}"
            raise ValueError(msg)
        if delta_min <= 0.0:
            raise ValueError(f"delta_min must be strictly positive, got {delta_min}")

        self._base_factory: Callable[[], OnlineMethod] | None = (
            base if callable(base) else None
        )
        if callable(base):
            self.base: OnlineMethod = base()
        elif base is not None:
            self.base = base
        else:
            self.base = ACI(gamma=0.02, max_width=max_width, q_init=q_init)
        if safe_mode == "compensate" and not hasattr(self.base, "gamma"):
            raise TypeError("safe_mode='compensate' requires a base calibrator with a 'gamma' attr")

        self.eps = float(eps)
        self.probe_window = int(probe_window)
        self.baseline_window = int(baseline_window)
        self.min_samples = int(min_samples)
        self.z_crit = float(z_crit)
        self.confirm_steps = int(confirm_steps)
        self.alarm_threshold = float(alarm_threshold)
        self.safe_mode = safe_mode
        self.damp_factor = float(damp_factor)
        self.delta_min = float(delta_min)
        self.max_beta_comp = float(max_beta_comp)
        self._base_gamma: float = float(getattr(self.base, "gamma", 0.0))
        if name is not None:
            self.name = name
        elif safe_mode == "compensate":
            self.name = f"EC-ACI({self.base.name},e={eps:g})"
        else:
            self.name = f"ElasticityCP({self.base.name},e={eps:g})"

        self._rng: np.random.Generator = np.random.default_rng(0)
        self._delta_by_step: dict[int, float] = {}
        self._q_target_by_step: dict[int, float] = {}
        self._delta_buf: deque[float] = deque(maxlen=self.probe_window)
        self._tilde_s_buf: deque[float] = deque(maxlen=self.probe_window)
        self._score_baseline: deque[float] = deque(maxlen=self.baseline_window)

        self._last_beta: float = math.nan
        self._last_se: float = math.nan
        self._last_ci_low: float = math.nan
        self._last_ci_high: float = math.nan
        self._consec_alarm: int = 0
        self._alarm_active: bool = False
        self._last_q_target: float = q_init

        self._beta_hat_hist: list[float] = []
        self._beta_se_hist: list[float] = []
        self._beta_ci_low_hist: list[float] = []
        self._beta_ci_high_hist: list[float] = []
        self._alarm_hist: list[bool] = []
        self._gamma_eff_hist: list[float] = []

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        if self._base_factory is not None:
            self.base = self._base_factory()
            if hasattr(self.base, "gamma"):
                self._base_gamma = float(self.base.gamma)
        elif hasattr(self.base, "gamma"):
            self.base.gamma = self._base_gamma
        self.base.reset(alpha=alpha, seed=seed)
        # Offset probe RNG stream so it stays independent from env noise if same seed is passed
        self._rng = np.random.default_rng(int(seed) + 1_000_003)
        self._delta_by_step = {}
        self._q_target_by_step = {}
        self._delta_buf = deque(maxlen=self.probe_window)
        self._tilde_s_buf = deque(maxlen=self.probe_window)
        self._score_baseline = deque(maxlen=self.baseline_window)

        self._last_beta = math.nan
        self._last_se = math.nan
        self._last_ci_low = math.nan
        self._last_ci_high = math.nan
        self._consec_alarm = 0
        self._alarm_active = False
        self._last_q_target = self.q_init

        self._beta_hat_hist = []
        self._beta_se_hist = []
        self._beta_ci_low_hist = []
        self._beta_ci_high_hist = []
        self._alarm_hist = []
        self._gamma_eff_hist = []

    def _compute_gamma_eff(self) -> float:
        """Causal EC-ACI step scaling: gamma_0 / max(delta_min, 1 - clip(beta_hat, 0, max_beta)).

        Activates strictly when the rolling 95% upper CI stays below ``alarm_threshold`` (1.0),
        so uncertain or supercritical regimes fall back cleanly to the unboosted base step.
        """
        gamma_0 = self._base_gamma
        if self.safe_mode != "compensate":
            return gamma_0
        if (
            self._alarm_active
            or not math.isfinite(self._last_beta)
            or not math.isfinite(self._last_ci_high)
            or self._last_ci_high >= self.alarm_threshold
        ):
            return gamma_0
        beta_pos = float(np.clip(self._last_beta, 0.0, self.max_beta_comp))
        return gamma_0 / max(self.delta_min, 1.0 - beta_pos)

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        base_q_target, _ = self.base.predict(t, group=group)
        if self.safe_mode == "damp" and self._alarm_active:
            q_target = self._clip_q(
                (1.0 - self.damp_factor) * self._last_q_target + self.damp_factor * base_q_target
            )
        else:
            q_target = self._clip_q(base_q_target)
        self._last_q_target = q_target

        if 2.0 * self.eps <= self.max_width:
            q_center = float(np.clip(q_target, self.eps, self.max_width - self.eps))
            z_t = -1.0 if float(self._rng.integers(0, 2)) == 0 else 1.0
            delta_t = self.eps * z_t
            q_dep = q_center + delta_t
        else:
            z_t = -1.0 if float(self._rng.integers(0, 2)) == 0 else 1.0
            q_dep = self._clip_q(q_target + self.eps * z_t)
            delta_t = q_dep - q_target

        step = int(t)
        self._q_target_by_step[step] = q_target
        self._delta_by_step[step] = delta_t
        return q_target, q_dep

    def _estimate_elasticity(self) -> tuple[float, float, float, float]:
        n = len(self._delta_buf)
        if n < self.min_samples:
            return math.nan, math.nan, math.nan, math.nan

        x = np.asarray(self._delta_buf, dtype=np.float64)
        y = np.asarray(self._tilde_s_buf, dtype=np.float64)
        denom = float(np.dot(x, x))
        if denom <= 1e-12:
            return math.nan, math.nan, math.nan, math.nan

        beta_hat = float(np.dot(x, y) / denom)
        resid = y - beta_hat * x
        # Eicker-Huber-White sandwich SE: equals sigma_tilde / (eps * sqrt(W)) for exact +-eps
        meat = float(np.dot(x * x, resid * resid))
        se = math.sqrt(max(0.0, meat)) / denom
        # Small-sample variance safeguard
        if n > 1 and se == 0.0:
            se = 0.0
        ci_low = beta_hat - self.z_crit * se
        ci_high = beta_hat + self.z_crit * se
        return beta_hat, se, ci_low, ci_high

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        gamma_eff = self._compute_gamma_eff()
        if self.safe_mode == "compensate" and hasattr(self.base, "gamma"):
            self.base.gamma = gamma_eff
        self.base.update(t, obs_list, q_deployed_hist)

        for obs_step, score, _ in obs_list:
            s_val = float(score)
            step = int(obs_step)
            delta = self._delta_by_step.pop(step, None)
            self._q_target_by_step.pop(step, None)

            if len(self._score_baseline) >= 1 and delta is not None and abs(delta) > 1e-12:
                mu_prev = float(np.mean(self._score_baseline))
                tilde_s = s_val - mu_prev
                self._delta_buf.append(delta)
                self._tilde_s_buf.append(tilde_s)

            self._score_baseline.append(s_val)

            beta_hat, se, ci_low, ci_high = self._estimate_elasticity()
            self._last_beta = beta_hat
            self._last_se = se
            self._last_ci_low = ci_low
            self._last_ci_high = ci_high

            if math.isfinite(ci_low) and ci_low >= self.alarm_threshold:
                self._consec_alarm += 1
                if self._consec_alarm >= self.confirm_steps:
                    self._alarm_active = True
            else:
                self._consec_alarm = 0

        self._beta_hat_hist.append(self._last_beta)
        self._beta_se_hist.append(self._last_se)
        self._beta_ci_low_hist.append(self._last_ci_low)
        self._beta_ci_high_hist.append(self._last_ci_high)
        self._alarm_hist.append(self._alarm_active)
        self._gamma_eff_hist.append(gamma_eff)

    def diagnostics(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "beta_hat": np.asarray(self._beta_hat_hist, dtype=np.float64),
            "beta_se": np.asarray(self._beta_se_hist, dtype=np.float64),
            "beta_ci_low": np.asarray(self._beta_ci_low_hist, dtype=np.float64),
            "beta_ci_high": np.asarray(self._beta_ci_high_hist, dtype=np.float64),
            "alarm": np.asarray(self._alarm_hist, dtype=bool),
        }
        if self.safe_mode == "compensate":
            out["gamma_eff"] = np.asarray(self._gamma_eff_hist, dtype=np.float64)
        return out
