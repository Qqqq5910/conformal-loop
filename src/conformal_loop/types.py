"""Shared interfaces and data structures for conformal-loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class StepObs:
    """Single-step outcome produced by a closed-loop environment."""

    y: float
    y_hat: float
    score: float
    group: int
    true_beta: float
    true_w_exo: float
    is_delayed: bool
    observed_score: float | None


class BaseEnv(ABC):
    """Abstract base class for closed-loop performative conformal environments."""

    name: str
    horizon: int
    alpha: float
    max_width: float
    params: dict[str, Any] = field(default_factory=dict)

    @abstractmethod
    def reset(self, seed: int = 0) -> None:
        """Reset RNG state, internal queue/dynamics, and feedback buffer."""

    @abstractmethod
    def peek_group(self, t: int) -> int:
        """Return group indicator (0 or 1) at step t without advancing state."""

    @abstractmethod
    def step(self, t: int, q_deployed: float) -> StepObs:
        """Advance environment by one step given the deployed interval radius q_deployed."""

    @abstractmethod
    def pop_feedback(self, t: int) -> list[tuple[int, float, int]]:
        """Return newly observable feedback tuples (obs_step, score, group) due at step t."""


@runtime_checkable
class OnlineMethod(Protocol):
    """Protocol implemented by all online conformal prediction methods."""

    name: str

    def reset(self, alpha: float = 0.10, seed: int = 0) -> None:
        """Reset internal state before a new trajectory."""
        ...

    def predict(self, t: int, group: int = 0) -> tuple[float, float]:
        """Return (q_target, q_deployed) at step t for the given group."""
        ...

    def update(
        self,
        t: int,
        obs_list: list[tuple[int, float, int]],
        q_deployed_hist: np.ndarray,
    ) -> None:
        """Consume realized feedback tuples (obs_step, score, group) available at step t."""
        ...
