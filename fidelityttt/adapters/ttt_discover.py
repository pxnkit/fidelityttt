from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FixedFidelityUpdate:
    rewards: list[float]
    beta: float = 2.0

    def entropic_weights(self) -> list[float]:
        rewards = np.asarray(self.rewards, dtype=float)
        logits = self.beta * (rewards - np.max(rewards))
        weights = np.exp(logits)
        weights /= max(float(np.mean(weights)), 1e-8)
        return weights.tolist()


class SingleFidelityTestTimeAdapter:
    """Lightweight fixed-fidelity reuse baseline with max-oriented weighting."""

    def __init__(self, exploration: float = 1.2):
        self.exploration = exploration
        self.visits: dict[str, int] = {}
        self.values: dict[str, float] = {}

    def reuse_score(self, state_id: str, total_visits: int) -> float:
        visits = self.visits.get(state_id, 0)
        value = self.values.get(state_id, 0.0)
        return value + self.exploration * np.sqrt((1 + total_visits) / (1 + visits))

    def observe(self, state_id: str, reward: float) -> None:
        self.visits[state_id] = self.visits.get(state_id, 0) + 1
        self.values[state_id] = max(self.values.get(state_id, 0.0), reward)

