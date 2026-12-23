"""Five closed-loop performative conformal prediction environments.

All environments enforce non-negative conformity scores ``s_t = max(0, raw_score)``
by default (``score_floor=0.0``) for v0.1 compatibility and realistic SLA/queue domains.
Setting ``score_floor=None`` runs unclamped linear feedback (optionally with
``q_ref=0.0`` so there is no degenerate ``q = 0`` basin where negative raw scores
collapse to zero and are trivially covered by an empty interval).

Exogenous damping follows Lee & Zrnic (arXiv:2606.07890v1, Eq. 3): at each step,
with probability ``w_exo`` the realization is drawn from an un-reactive exogenous
component (``q_eff = q_ref``), producing the exact mixture
``D_t(q) = w_exo * P_exo + (1 - w_exo) * D_react(q)``.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np

from conformal_loop.types import BaseEnv, StepObs


class _PerformativeEnvBase(BaseEnv):
    """Common machinery for seeded dynamics, delayed feedback queue, and w_exo mixture."""

    def __init__(
        self,
        *,
        name: str,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 0.0,
        tau: int = 0,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        q_ref: float = 5.0,
        probe_ceiling: float = 40.0,
        base_level: float = 5.0,
        sigma0: float = 0.9,
        sigma1: float = 1.1,
        score_floor: float | None = 0.0,
        score_jump: float = 0.0,
        score_jump_step: int | None = None,
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if tau < 0:
            raise ValueError("tau must be non-negative")
        if not (0.0 <= w_exo <= 1.0):
            raise ValueError("w_exo must be in [0, 1]")

        self.name = name
        self.horizon = int(horizon)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tau = int(tau)
        self.w_exo = float(w_exo)
        self.max_width = float(max_width)
        self.q_ref = float(q_ref)
        self.probe_ceiling = float(probe_ceiling)
        self.base_level = float(base_level)
        self.sigma0 = float(sigma0)
        self.sigma1 = float(sigma1)
        self.score_floor = None if score_floor is None else float(score_floor)
        self.score_jump = float(score_jump)
        self.score_jump_step = None if score_jump_step is None else int(score_jump_step)

        self.params: dict[str, Any] = {
            "name": self.name,
            "horizon": self.horizon,
            "alpha": self.alpha,
            "beta": self.beta,
            "tau": self.tau,
            "w_exo": self.w_exo,
            "max_width": self.max_width,
            "q_ref": self.q_ref,
            "probe_ceiling": self.probe_ceiling,
            "score_floor": self.score_floor,
            "score_jump": self.score_jump,
            "score_jump_step": self.score_jump_step,
        }

        self._rng = np.random.default_rng(0)
        self._feedback_heap: list[tuple[int, int, float, int]] = []
        self._ar_state = 0.0
        self._last_shift = 0.0

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._feedback_heap = []
        self._ar_state = 0.0
        self._last_shift = 0.0

    def peek_group(self, t: int) -> int:
        # Balanced alternating 50-step peak (1) / off-peak (0) blocks
        return 1 if ((t // 50) % 2 == 1) else 0

    def true_beta_at(self, t: int) -> float:
        return self.beta

    def _base_drift(self, t: int, group: int) -> float:
        return 0.0

    def _noise_scale(self, t: int, group: int) -> float:
        return self.sigma1 if group == 1 else self.sigma0

    def _dynamics_extra(self, t: int, group: int, q_delta: float, is_exo: bool) -> float:
        return 0.0

    def _effective_q(self, q_deployed: float) -> float:
        if not np.isfinite(q_deployed):
            return self.probe_ceiling if q_deployed > 0 else 0.0
        return float(np.clip(q_deployed, 0.0, self.probe_ceiling))

    def step(self, t: int, q_deployed: float) -> StepObs:
        group = self.peek_group(t)
        nominal_beta = self.true_beta_at(t)
        is_exo = bool(self.w_exo > 0.0 and self._rng.random() < self.w_exo)

        q_eff = self._effective_q(q_deployed)
        q_delta = 0.0 if is_exo else (q_eff - self.q_ref)

        jump = (
            self.score_jump
            if (self.score_jump_step is not None and t >= self.score_jump_step)
            else 0.0
        )
        mu_t = self.base_level + self._base_drift(t, group) + jump
        sigma_t = self._noise_scale(t, group)
        noise = float(self._rng.normal(0.0, sigma_t))
        extra = self._dynamics_extra(t, group, q_delta, is_exo)

        raw_score = mu_t + nominal_beta * q_delta + extra + noise
        score = float(raw_score if self.score_floor is None else max(self.score_floor, raw_score))

        # Baseline forecast ignoring performative shift so |y - y_hat| == score when score >= 0
        y_hat = float(10.0 + 2.0 * np.sin(2.0 * np.pi * t / 400.0))
        y = y_hat + score

        is_delayed = self.tau > 0
        release_step = t + self.tau
        heapq.heappush(self._feedback_heap, (release_step, t, score, group))

        return StepObs(
            y=y,
            y_hat=y_hat,
            score=score,
            group=group,
            true_beta=nominal_beta,
            true_w_exo=self.w_exo,
            is_delayed=is_delayed,
            observed_score=None if is_delayed else score,
        )

    def pop_feedback(self, t: int) -> list[tuple[int, float, int]]:
        ready: list[tuple[int, float, int]] = []
        while self._feedback_heap and self._feedback_heap[0][0] <= t:
            _, obs_step, score, group = heapq.heappop(self._feedback_heap)
            ready.append((obs_step, score, group))
        return ready


class ExogenousEnv(_PerformativeEnvBase):
    """Control environment with zero feedback (beta = 0) and mild seasonal/group drift."""

    def __init__(
        self,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 0.0,
        tau: int = 0,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        score_floor: float | None = 0.0,
    ) -> None:
        super().__init__(
            name="exogenous",
            horizon=horizon,
            alpha=alpha,
            beta=0.0,
            tau=tau,
            w_exo=w_exo,
            max_width=max_width,
            score_floor=score_floor,
            sigma0=0.9,
            sigma1=1.1,
        )

    def _base_drift(self, t: int, group: int) -> float:
        return 0.5 * float(np.sin(2.0 * np.pi * t / 600.0)) + (0.35 if group == 1 else 0.0)


class EtaCongestionEnv(_PerformativeEnvBase):
    """Restaurant / ER wait-time ETA feedback with AR(1) queue persistence and delay."""

    def __init__(
        self,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 0.7,
        tau: int = 5,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        ar_coef: float = 0.35,
        score_floor: float | None = 0.0,
    ) -> None:
        super().__init__(
            name="eta_congestion",
            horizon=horizon,
            alpha=alpha,
            beta=beta,
            tau=tau,
            w_exo=w_exo,
            max_width=max_width,
            score_floor=score_floor,
            sigma0=0.85,
            sigma1=1.20,
        )
        self.ar_coef = float(ar_coef)
        self.params["ar_coef"] = self.ar_coef

    def _base_drift(self, t: int, group: int) -> float:
        return 0.6 * float(np.sin(2.0 * np.pi * t / 400.0)) + (0.5 if group == 1 else 0.0)

    def _dynamics_extra(self, t: int, group: int, q_delta: float, is_exo: bool) -> float:
        shock = float(self._rng.normal(0.0, 0.25))
        self._ar_state = self.ar_coef * self._ar_state + shock
        return self._ar_state


class RoutingFeedbackEnv(_PerformativeEnvBase):
    """Traffic ETA routing feedback with commute waves and delayed congestion spillover."""

    def __init__(
        self,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 0.9,
        tau: int = 8,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        carryover: float = 0.15,
        score_floor: float | None = 0.0,
    ) -> None:
        super().__init__(
            name="routing_feedback",
            horizon=horizon,
            alpha=alpha,
            beta=beta,
            tau=tau,
            w_exo=w_exo,
            max_width=max_width,
            score_floor=score_floor,
            sigma0=0.85,
            sigma1=1.15,
        )
        self.carryover = float(carryover)
        self.params["carryover"] = self.carryover

    def peek_group(self, t: int) -> int:
        # Asymmetric commute peaks (1 = rush hour, 40% of time)
        return 1 if (t % 100) < 40 else 0

    def _base_drift(self, t: int, group: int) -> float:
        wave = 0.7 * float(np.sin(2.0 * np.pi * t / 250.0))
        return wave + (0.6 if group == 1 else 0.0)

    def _dynamics_extra(self, t: int, group: int, q_delta: float, is_exo: bool) -> float:
        prev = self._last_shift
        self._last_shift = self.beta * q_delta if not is_exo else 0.0
        return self.carryover * np.tanh(prev / 5.0) * 1.5


class StrategicCreditEnv(_PerformativeEnvBase):
    """Clean threshold-gaming / adverse-selection score response mirroring 2611.05277 §2.4."""

    def __init__(
        self,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 0.6,
        tau: int = 0,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        q_ref: float = 5.0,
        probe_ceiling: float | None = None,
        score_floor: float | None = 0.0,
        score_jump: float = 0.0,
        score_jump_step: int | None = None,
    ) -> None:
        p_ceil = max(40.0, max_width + 5.0) if probe_ceiling is None else float(probe_ceiling)
        super().__init__(
            name="strategic_credit",
            horizon=horizon,
            alpha=alpha,
            beta=beta,
            tau=tau,
            w_exo=w_exo,
            max_width=max_width,
            q_ref=q_ref,
            probe_ceiling=p_ceil,
            score_floor=score_floor,
            score_jump=score_jump,
            score_jump_step=score_jump_step,
            sigma0=1.0,
            sigma1=1.0,
        )

    def _base_drift(self, t: int, group: int) -> float:
        return 0.4 if group == 1 else 0.0


class RegimeJumpEnv(_PerformativeEnvBase):
    """Abrupt performative regime shift: beta jumps from beta_pre (0.3) to beta_post (1.2)."""

    def __init__(
        self,
        horizon: int = 5000,
        alpha: float = 0.10,
        beta: float = 1.2,
        beta_pre: float = 0.3,
        jump_step: int = 2500,
        tau: int = 0,
        w_exo: float = 0.0,
        max_width: float = 35.0,
        score_floor: float | None = 0.0,
    ) -> None:
        super().__init__(
            name="regime_jump",
            horizon=horizon,
            alpha=alpha,
            beta=beta,
            tau=tau,
            w_exo=w_exo,
            max_width=max_width,
            score_floor=score_floor,
            sigma0=0.95,
            sigma1=1.05,
        )
        self.beta_pre = float(beta_pre)
        self.beta_post = float(beta)
        self.jump_step = int(jump_step)
        self.params["beta_pre"] = self.beta_pre
        self.params["beta_post"] = self.beta_post
        self.params["jump_step"] = self.jump_step

    def true_beta_at(self, t: int) -> float:
        return self.beta_pre if t < self.jump_step else self.beta_post

    def _base_drift(self, t: int, group: int) -> float:
        return 0.3 * float(np.sin(2.0 * np.pi * t / 500.0)) + (0.25 if group == 1 else 0.0)


ENV_REGISTRY: dict[str, type[_PerformativeEnvBase]] = {
    "exogenous": ExogenousEnv,
    "eta_congestion": EtaCongestionEnv,
    "routing_feedback": RoutingFeedbackEnv,
    "strategic_credit": StrategicCreditEnv,
    "regime_jump": RegimeJumpEnv,
}


def make_env(name: str, **kwargs: Any) -> _PerformativeEnvBase:
    """Instantiate a closed-loop environment by registry name."""
    if name not in ENV_REGISTRY:
        raise ValueError(f"Unknown env {name!r}; expected one of {sorted(ENV_REGISTRY)}")
    return ENV_REGISTRY[name](**kwargs)
