"""Baseline online and static conformal prediction methods for closed-loop experiments.

All methods implement the shared ``OnlineMethod`` interface from ``#97``:
- ``reset(alpha: float = 0.10, seed: int = 0) -> None``
- ``predict(t: int, group: int = 0) -> tuple[float, float]`` returning ``(q_target, q_deployed)``
- ``update(t: int, obs_list: list[tuple[int, float, int]], q_deployed_hist: np.ndarray) -> None``
- ``diagnostics() -> dict[str, np.ndarray]``

Every method handles delayed feedback tuples ``(obs_step, score, group)`` identically and
prevents silent ``NaN``/``inf`` overflow when feedback loops drive thresholds unbounded.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from conformal_loop.types import OnlineMethod

__all__ = [
    "ACI",
    "ConformalPID",
    "DampedPOGO",
    "DtACI",
    "MFPCP",
    "POGO",
    "PhaseSplit",
    "BaseOnlineMethod",
    "OnlineMethod",
    "SplitCP",
]


def _safe_quantile(scores: list[float] | deque[float] | np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile with safe boundary behavior."""
    n = len(scores)
    if n == 0:
        return 0.0
    if level <= 0.0:
        return 0.0
    if level >= 1.0:
        return math.inf
    arr = np.asarray(scores, dtype=np.float64)
    k = int(math.ceil(level * (n + 1)))
    if k > n:
        return math.inf
    k = max(1, k)
    return float(np.partition(arr, k - 1)[k - 1])


def _empirical_cdf_complement(scores: deque[float] | list[float], value: float) -> float:
    """Return P_emp(S >= value) used as beta_t = sup{b : value <= Q_{1-b}(scores)}."""
    n = len(scores)
    if n == 0:
        return 0.5
    arr = np.asarray(scores, dtype=np.float64)
    return float(np.mean(arr >= value))


class BaseOnlineMethod:
    """Common utilities and telemetry defaults for conformal methods."""

    name: str = "Base"

    def __init__(self, max_width: float = 35.0, q_init: float = 1.0) -> None:
        self.max_width = float(max_width)
        self.q_init = float(q_init)
        self.alpha: float = 0.10
        self.seed: int = 0

    def _clip_q(self, q: float) -> float:
        if math.isnan(q):
            return self.max_width
        if q >= self.max_width:
            return self.max_width
        if q <= 0.0:
            return 0.0
        return float(q)

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        self.alpha = float(alpha)
        self.seed = int(seed)

    def diagnostics(self) -> dict[str, np.ndarray]:
        return {}


class SplitCP(BaseOnlineMethod):
    """Static split conformal calibration on the first ``calib_size`` realized scores."""

    def __init__(
        self,
        calib_size: int = 500,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.calib_size = int(calib_size)
        self.name = name or f"SplitCP(n={calib_size})"
        self._scores: list[float] = []
        self._q_hat: float = q_init
        self._calibrated: bool = False

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        self._scores = []
        self._q_hat = self.q_init
        self._calibrated = False

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        del t, group
        q = self._clip_q(self._q_hat)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t, q_deployed_hist
        if self._calibrated:
            return
        for _, score, _ in obs_list:
            if len(self._scores) < self.calib_size:
                self._scores.append(float(score))
            if len(self._scores) >= self.calib_size:
                q_raw = _safe_quantile(self._scores, 1.0 - self.alpha)
                self._q_hat = self._clip_q(q_raw)
                self._calibrated = True
                break


class ACI(BaseOnlineMethod):
    """Adaptive Conformal Inference (Gibbs & Candes, 2021).

    Maintains ``alpha_t`` updated from realized miscoverage indicators and maps
    ``1 - alpha_t`` onto the empirical quantile of a sliding window of observed scores.
    When ``alpha_t <= 0`` the method outputs ``max_width`` (vacuous set); when
    ``alpha_t >= 1`` it outputs ``0.0`` (empty/collapsed interval).
    """

    def __init__(
        self,
        gamma: float = 0.02,
        window: int = 500,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.gamma = float(gamma)
        self.window = int(window)
        self.name = name or f"ACI(g={gamma:g})"
        self._alpha_t: float = 0.10
        self._scores: deque[float] = deque(maxlen=self.window)

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        self._alpha_t = float(alpha)
        self._scores = deque(maxlen=self.window)

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        del t, group
        if len(self._scores) < 10:
            q = self._clip_q(self.q_init)
            return q, q
        if self._alpha_t <= 0.0:
            return self.max_width, self.max_width
        if self._alpha_t >= 1.0:
            return 0.0, 0.0
        q_raw = _safe_quantile(self._scores, 1.0 - self._alpha_t)
        q = self._clip_q(q_raw)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t
        for obs_step, score, _ in obs_list:
            q_dep = float(q_deployed_hist[obs_step])
            err = 1.0 if float(score) > q_dep else 0.0
            self._alpha_t = float(np.clip(self._alpha_t + self.gamma * (self.alpha - err), 0.0, 1.0))
            self._scores.append(float(score))


class DtACI(BaseOnlineMethod):
    """Dynamically-Tuned ACI via fixed-share exponential weights (Gibbs & Candes, 2024).

    Tracks a bank of candidate step sizes ``gammas`` using the pinball loss in ``alpha``-space
    against the realized score-rank threshold ``beta_t = P_emp(S >= s_t)``. Uses the exact
    probability-weighted mixture mean of candidate ``alpha_i`` for low-variance determinism.
    """

    def __init__(
        self,
        gammas: tuple[float, ...] = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128),
        window: int = 500,
        eta: float = 2.0,
        sigma: float = 1.0 / 500.0,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str = "DtACI",
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.gammas = tuple(float(g) for g in gammas)
        self.window = int(window)
        self.eta = float(eta)
        self.sigma = float(sigma)
        self.name = name
        self._scores: deque[float] = deque(maxlen=self.window)
        self._alphas: np.ndarray = np.empty(0, dtype=np.float64)
        self._log_weights: np.ndarray = np.empty(0, dtype=np.float64)
        self._alpha_t: float = 0.10

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        k = len(self.gammas)
        self._alphas = np.full(k, float(alpha), dtype=np.float64)
        self._log_weights = np.zeros(k, dtype=np.float64)
        self._alpha_t = float(alpha)
        self._scores = deque(maxlen=self.window)

    def _probs(self) -> np.ndarray:
        shifted = self._log_weights - float(np.max(self._log_weights))
        w = np.exp(shifted)
        total = float(np.sum(w))
        if total <= 0.0 or not math.isfinite(total):
            return np.full(len(self.gammas), 1.0 / len(self.gammas), dtype=np.float64)
        return w / total

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        del t, group
        if len(self._scores) < 10:
            q = self._clip_q(self.q_init)
            return q, q
        if self._alpha_t <= 0.0:
            return self.max_width, self.max_width
        if self._alpha_t >= 1.0:
            return 0.0, 0.0
        q_raw = _safe_quantile(self._scores, 1.0 - self._alpha_t)
        q = self._clip_q(q_raw)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t
        k = len(self.gammas)
        gammas = np.asarray(self.gammas, dtype=np.float64)
        for obs_step, score, _ in obs_list:
            s_val = float(score)
            q_dep = float(q_deployed_hist[obs_step])
            err_deployed = 1.0 if s_val > q_dep else 0.0

            if len(self._scores) >= 10:
                beta_t = _empirical_cdf_complement(self._scores, s_val)
                u = beta_t - self._alphas
                # Exact quantile pinball loss in alpha space: minimized at alpha_i == beta_t
                pinball = u * (self.alpha - (u < 0.0).astype(np.float64))
                # Update candidate weights via fixed-share Hedge
                self._log_weights -= self.eta * pinball
                p_upd = self._probs()
                p_mix = (1.0 - self.sigma) * p_upd + (self.sigma / k)
                self._log_weights = np.log(np.maximum(p_mix, 1e-300))

                # Update each candidate ACI tracker against its own quantile threshold
                sorted_scores = np.sort(np.asarray(self._scores, dtype=np.float64))
                n_s = sorted_scores.size
                errs = np.empty(k, dtype=np.float64)
                for i in range(k):
                    ai = float(self._alphas[i])
                    if ai <= 0.0:
                        qi = math.inf
                    elif ai >= 1.0:
                        qi = 0.0
                    else:
                        idx_k = int(math.ceil((1.0 - ai) * (n_s + 1)))
                        qi = math.inf if idx_k > n_s else float(sorted_scores[max(1, idx_k) - 1])
                    errs[i] = 1.0 if s_val > qi else 0.0
                self._alphas = np.clip(self._alphas + gammas * (self.alpha - errs), 0.0, 1.0)
                self._alpha_t = float(np.dot(p_mix, self._alphas))
            else:
                self._alpha_t = float(
                    np.clip(self._alpha_t + 0.02 * (self.alpha - err_deployed), 0.0, 1.0)
                )
                self._alphas.fill(self._alpha_t)

            self._scores.append(s_val)


class ConformalPID(BaseOnlineMethod):
    """Conformal PID Controller (Angelopoulos, Candes & Tibshirani, 2023).

    Combines quantile tracking (P), a saturating ``tan`` error integrator (I), and an
    optional clipped residual-derivative term (D):
        q_{tracker,t+1} = q_{tracker,t} + eta * (err_t - alpha)
        I_{t+1}         = Ki * tan(clip(err_sum * log(n+1) / (C_sat * (n+1)), -lim, +lim))
        D_{t+1}         = Kd * clip(score_t - score_{t-1}, -d_clip, d_clip)
        q_{t+1}         = clip(q_{tracker,t+1} + I_{t+1} + D_{t+1}, 0, max_width)
    """

    def __init__(
        self,
        eta: float = 0.10,
        k_i: float = 0.25,
        c_sat: float = 0.50,
        k_d: float = 0.05,
        d_clip: float = 5.0,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str = "ConformalPID",
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.eta = float(eta)
        self.k_i = float(k_i)
        self.c_sat = float(c_sat)
        self.k_d = float(k_d)
        self.d_clip = float(d_clip)
        self.name = name
        self._q_tracker: float = q_init
        self._i_term: float = 0.0
        self._d_term: float = 0.0
        self._err_sum: float = 0.0
        self._n_obs: int = 0
        self._prev_score: float | None = None

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        self._q_tracker = self.q_init
        self._i_term = 0.0
        self._d_term = 0.0
        self._err_sum = 0.0
        self._n_obs = 0
        self._prev_score = None

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        del t, group
        q = self._clip_q(self._q_tracker + self._i_term + self._d_term)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t
        tan_lim = (math.pi / 2.0) - 1e-3
        for obs_step, score, _ in obs_list:
            s_val = float(score)
            q_dep = float(q_deployed_hist[obs_step])
            err = 1.0 if s_val > q_dep else 0.0
            delta_e = err - self.alpha

            self._n_obs += 1
            self._err_sum += delta_e
            # Quantile tracker (P) clipped so extreme runaway remains numerically bounded
            self._q_tracker = float(
                np.clip(self._q_tracker + self.eta * delta_e, -self.max_width, 2.0 * self.max_width)
            )
            # Saturating tangent integrator (I)
            denom = max(1e-6, self.c_sat * (self._n_obs + 1.0))
            arg = (self._err_sum * math.log(self._n_obs + 1.0)) / denom
            arg_clipped = float(np.clip(arg, -tan_lim, tan_lim))
            self._i_term = float(
                np.clip(self.k_i * math.tan(arg_clipped), -self.max_width, self.max_width)
            )
            # Lightweight derivative scorecast damping (D)
            if self._prev_score is not None and self.k_d != 0.0:
                diff = float(np.clip(s_val - self._prev_score, -self.d_clip, self.d_clip))
                self._d_term = self.k_d * diff
            else:
                self._d_term = 0.0
            self._prev_score = s_val


class POGO(BaseOnlineMethod):
    """Portfolios for Online Group Conformal (Bharti et al., arXiv:2606.00419v5).

    Uses the exact closed-form Universal Portfolio update (Eq. 10) for binary group
    indicators with Jeffreys prior. By default augments ``c_t = [1, I(g=0), I(g=1)]``
    so marginal + both group guarantees hold simultaneously without a learning rate.
    Stores per-step ``beta_t`` so delayed feedback updates use the exact betting
    fraction that was active when ``obs_step`` was predicted.
    """

    def __init__(
        self,
        num_groups: int = 2,
        use_groups: bool = True,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.num_groups = int(num_groups)
        self.use_groups = bool(use_groups)
        self._k = (1 + self.num_groups) if self.use_groups else 1
        default_name = "POGO" if self.use_groups else "UP-OCP"
        self.name = name or default_name
        self._wealth: np.ndarray = np.empty(0, dtype=np.float64)
        self._seen: np.ndarray = np.empty(0, dtype=np.float64)
        self._misses: np.ndarray = np.empty(0, dtype=np.float64)
        self._beta_hist: dict[int, np.ndarray] = {}
        self._wealth_cap: float = max(1e6, 1e3 * self.max_width)
        self._wealth0_hist: list[float] = []

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        self._wealth = np.full(self._k, 1.0 / self._k, dtype=np.float64)
        self._seen = np.zeros(self._k, dtype=np.float64)
        self._misses = np.zeros(self._k, dtype=np.float64)
        self._beta_hist = {}
        self._wealth0_hist = []

    def _group_vec(self, group: int) -> np.ndarray:
        c = np.zeros(self._k, dtype=np.float64)
        c[0] = 1.0
        if self.use_groups:
            idx = 1 + int(group)
            if 1 <= idx < self._k:
                c[idx] = 1.0
        return c

    def _current_beta(self) -> np.ndarray:
        lam = (self._misses + 0.5) / (self._seen + 1.0)
        denom = self.alpha * (1.0 - self.alpha)
        beta = (lam - self.alpha) / denom
        return np.clip(beta, -1.0 / (1.0 - self.alpha), 1.0 / self.alpha)

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        beta = self._current_beta()
        self._beta_hist[int(t)] = beta.copy()
        theta = beta * self._wealth
        c = self._group_vec(group)
        tau_raw = float(np.dot(theta, c))
        q = self._clip_q(tau_raw)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t
        for obs_step, score, group in obs_list:
            q_dep = float(q_deployed_hist[obs_step])
            covered = 1.0 if float(score) <= q_dep else 0.0
            missed = 1.0 - covered
            c = self._group_vec(group)
            # Subgradient g_{t,j} = [1{S_t <= tau_t} - (1 - alpha)] * c_j(X_t)
            g = (covered - (1.0 - self.alpha)) * c
            beta_obs = self._beta_hist.pop(int(obs_step), self._current_beta())

            mult = np.maximum(1e-12, 1.0 - beta_obs * g)
            self._wealth = np.minimum(self._wealth * mult, self._wealth_cap)
            self._seen += c
            self._misses += missed * c
        self._wealth0_hist.append(float(self._wealth[0]))

    def diagnostics(self) -> dict[str, np.ndarray]:
        return {"wealth0": np.asarray(self._wealth0_hist, dtype=np.float64)}


class DampedPOGO(POGO):
    """Fractional-Kelly / log-wealth damped POGO control for delayed feedback.

    Raises each multiplicative wealth update to ``1 / (delay + 1)`` so ``delay`` stale
    in-flight observations compound at most like a single un-delayed bet instead of ``5^delay``.
    Optional ``beta_cap`` further bounds leverage magnitude. Reduces exactly to ``POGO`` at
    ``delay=0`` and ``beta_cap=None``.
    """

    def __init__(
        self,
        delay: int = 0,
        beta_cap: float | None = None,
        num_groups: int = 2,
        use_groups: bool = True,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        if delay < 0:
            raise ValueError(f"delay must be non-negative, got {delay}")
        if beta_cap is not None and beta_cap <= 0.0:
            raise ValueError(f"beta_cap must be positive or None, got {beta_cap}")
        self.delay = int(delay)
        self.beta_cap = float(beta_cap) if beta_cap is not None else None
        self._exponent = 1.0 / float(self.delay + 1)
        default_name = f"DampedPOGO(d={self.delay})"
        super().__init__(
            num_groups=num_groups,
            use_groups=use_groups,
            max_width=max_width,
            q_init=q_init,
            name=name or default_name,
        )

    def _current_beta(self) -> np.ndarray:
        beta = super()._current_beta()
        if self.beta_cap is not None:
            beta = np.clip(beta, -self.beta_cap, self.beta_cap)
        return beta

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t
        for obs_step, score, group in obs_list:
            q_dep = float(q_deployed_hist[obs_step])
            covered = 1.0 if float(score) <= q_dep else 0.0
            missed = 1.0 - covered
            c = self._group_vec(group)
            g = (covered - (1.0 - self.alpha)) * c
            beta_obs = self._beta_hist.pop(int(obs_step), self._current_beta())

            mult = np.maximum(1e-12, 1.0 - beta_obs * g) ** self._exponent
            self._wealth = np.minimum(self._wealth * mult, self._wealth_cap)
            self._seen += c
            self._misses += missed * c
        self._wealth0_hist.append(float(self._wealth[0]))


class PhaseSplit(BaseOnlineMethod):
    """Interleaved-phase wrapper eliminating stale-bet updates under delayed feedback.

    Maintains ``delay + 1`` independent instances of ``base_factory()``, routing step ``t``
    to sub-instance ``t % (delay + 1)`` and dispatching each realized ``(obs_step, score, group)``
    tuple solely to sub-instance ``obs_step % (delay + 1)``. Generalizes delayed-feedback
    phase splitting (cf. arXiv:2609.07251 for ACI) to betting/portfolio OCP methods such as
    ``POGO`` and ``UP-OCP``. At ``delay=0``, reduces identically to the unwrapped base method.
    """

    def __init__(
        self,
        base_factory: Callable[[], OnlineMethod],
        delay: int = 0,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        if delay < 0:
            raise ValueError(f"delay must be non-negative, got {delay}")
        super().__init__(max_width=max_width, q_init=q_init)
        self.base_factory = base_factory
        self.delay = int(delay)
        self.n_phases = self.delay + 1
        self._phases: list[OnlineMethod] = [base_factory() for _ in range(self.n_phases)]
        self.name = name or f"PhaseSplit({self._phases[0].name},d={self.delay})"
        self._wealth0_hist: list[float] = []

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        self._phases = [self.base_factory() for _ in range(self.n_phases)]
        for i, phase in enumerate(self._phases):
            phase.reset(alpha=alpha, seed=seed + i)
        self._wealth0_hist = []

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        phase = self._phases[int(t) % self.n_phases]
        return phase.predict(t, group=group)

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        if obs_list:
            buckets: dict[int, list[tuple[int, float, int]]] = {}
            for obs in obs_list:
                idx = int(obs[0]) % self.n_phases
                buckets.setdefault(idx, []).append(obs)
            for idx, bucket in buckets.items():
                self._phases[idx].update(t, bucket, q_deployed_hist)
        # Expose active phase-0 wealth if wrapping POGO-family methods
        ref = self._phases[0]
        if hasattr(ref, "_wealth") and len(ref._wealth) > 0:
            self._wealth0_hist.append(float(ref._wealth[0]))

    def diagnostics(self) -> dict[str, np.ndarray]:
        if self._wealth0_hist:
            return {"wealth0": np.asarray(self._wealth0_hist, dtype=np.float64)}
        return {}


class MFPCP(BaseOnlineMethod):
    """Static Model-Free Performative CP baseline (adapted from arXiv:2611.05277 Alg. 1).

    Splits the first ``calib_budget`` steps into ``T_rounds = ceil(log(n) / log(1/L_assumed))``
    retraining rounds (updating a simple running location/quantile state) plus one final
    held-out split-conformal calibration round ``S_{T+1}``, then freezes ``q_hat`` for the
    remainder of the stream. Exposes why static equilibrium calibration breaks when
    ``L >= 1`` or under abrupt regime shifts.
    """

    def __init__(
        self,
        calib_budget: int = 1000,
        l_assumed: float = 0.5,
        max_width: float = 35.0,
        q_init: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(max_width=max_width, q_init=q_init)
        self.calib_budget = int(calib_budget)
        self.l_assumed = float(l_assumed)
        self.name = name or f"MF-PCP(L={l_assumed:g})"
        self._t_rounds: int = 1
        self._round_len: int = 1
        self._buf: list[float] = []
        self._round_idx: int = 0
        self._q_cur: float = q_init
        self._frozen: bool = False

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        super().reset(alpha=alpha, seed=seed)
        if self.l_assumed <= 0.0:
            self._t_rounds = 1
        else:
            l_eff = min(self.l_assumed, 0.99)
            denom = math.log(1.0 / l_eff)
            self._t_rounds = max(1, int(math.ceil(math.log(max(2, self.calib_budget)) / denom)))
        self._round_len = max(10, self.calib_budget // (self._t_rounds + 1))
        self._buf = []
        self._round_idx = 0
        self._q_cur = self.q_init
        self._frozen = False

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        del t, group
        q = self._clip_q(self._q_cur)
        return q, q

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        del t, q_deployed_hist
        if self._frozen:
            return
        for _, score, _ in obs_list:
            self._buf.append(float(score))
            if len(self._buf) >= self._round_len:
                q_raw = _safe_quantile(self._buf, 1.0 - self.alpha)
                self._q_cur = self._clip_q(q_raw)
                self._buf = []
                self._round_idx += 1
                if self._round_idx > self._t_rounds:
                    self._frozen = True
                    break
