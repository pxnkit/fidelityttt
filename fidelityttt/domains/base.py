from __future__ import annotations

from abc import ABC, abstractmethod

from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis


class FidelityDomain(ABC):
    name: str

    @abstractmethod
    def initial_hypotheses(self) -> list[Hypothesis]:
        raise NotImplementedError

    @abstractmethod
    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        raise NotImplementedError

    @abstractmethod
    def random_hypothesis(self, seed: int) -> Hypothesis:
        raise NotImplementedError

    @abstractmethod
    def fidelity_levels(self) -> list[FidelityLevel]:
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        hypothesis: Hypothesis,
        fidelity_id: str,
        seed: int,
        replicate_index: int = 0,
        step: int = 0,
    ) -> ExperimentResult:
        raise NotImplementedError

    @abstractmethod
    def oracle_best_score(self) -> float | None:
        raise NotImplementedError

