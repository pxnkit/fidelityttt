from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, Hypothesis


@dataclass
class BaselineTrace:
    name: str
    costs: list[float] = field(default_factory=list)
    best_verified: list[float] = field(default_factory=list)
    high_fidelity_evaluations: int = 0

    @property
    def final_score(self) -> float:
        return self.best_verified[-1] if self.best_verified else 0.0


class Baseline:
    name = "baseline"

    def run(
        self,
        domain: FidelityDomain,
        *,
        budget: float,
        high_fidelity_limit: int,
        seed: int,
    ) -> BaselineTrace:
        raise NotImplementedError

    @staticmethod
    def _pool(domain: FidelityDomain, seed: int, size: int = 24) -> list[Hypothesis]:
        pool = list(domain.initial_hypotheses())
        cursor = 0
        while len(pool) < size:
            parent = pool[cursor % len(pool)]
            pool.append(domain.mutate(parent, seed + cursor * 97))
            cursor += 1
        return pool[:size]

    @staticmethod
    def _record(
        trace: BaselineTrace,
        result: ExperimentResult,
        cost: float,
        best: float,
        high_id: str,
    ) -> tuple[float, float]:
        cost += result.cost
        if result.fidelity_id == high_id and result.passed_validity:
            best = max(best, result.score)
            trace.high_fidelity_evaluations += 1
        trace.costs.append(cost)
        trace.best_verified.append(best)
        return cost, best


class RandomSearch(Baseline):
    name = "RandomSearch"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        levels = sorted(domain.fidelity_levels(), key=lambda level: level.cost)
        high = levels[-1]
        cost = best = 0.0
        for index, hypothesis in enumerate(self._pool(domain, seed)):
            if cost + high.cost > budget or trace.high_fidelity_evaluations >= high_fidelity_limit:
                break
            result = domain.evaluate(hypothesis, high.fidelity_id, seed + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
        return trace


class FrozenEvolutionarySearch(Baseline):
    name = "FrozenEvolutionarySearch"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        high = max(domain.fidelity_levels(), key=lambda level: level.cost)
        population = domain.initial_hypotheses()
        cost = best = 0.0
        cursor = 0
        while cost + high.cost <= budget and trace.high_fidelity_evaluations < high_fidelity_limit:
            parent = population[cursor % len(population)]
            child = domain.mutate(parent, seed + cursor * 37)
            result = domain.evaluate(child, high.fidelity_id, seed + cursor, step=cursor)
            population.append(child)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
            cursor += 1
        return trace


class CheapProxyGreedy(Baseline):
    name = "CheapProxyGreedy"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        low, _, high = sorted(domain.fidelity_levels(), key=lambda level: level.cost)
        cost = best = 0.0
        ranked = []
        for index, hypothesis in enumerate(self._pool(domain, seed)):
            if cost + low.cost > budget:
                break
            result = domain.evaluate(hypothesis, low.fidelity_id, seed + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
            ranked.append((result.score, hypothesis))
        proxy_elite = sorted(ranked, reverse=True, key=lambda item: item[0])[:3]
        index = 0
        while proxy_elite:
            _, hypothesis = proxy_elite[index % len(proxy_elite)]
            if cost + high.cost > budget or trace.high_fidelity_evaluations >= high_fidelity_limit:
                break
            result = domain.evaluate(hypothesis, high.fidelity_id, seed + 1000 + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
            index += 1
        return trace


class EqualBudgetHighFidelity(RandomSearch):
    name = "EqualBudgetHighFidelity"


class Hyperband(Baseline):
    name = "Hyperband"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        low, medium, high = sorted(domain.fidelity_levels(), key=lambda level: level.cost)
        cost = best = 0.0
        active = self._pool(domain, seed)
        for stage, level in enumerate((low, medium, high)):
            scored = []
            for index, hypothesis in enumerate(active):
                if cost + level.cost > budget:
                    break
                if level.is_confirmatory and trace.high_fidelity_evaluations >= high_fidelity_limit:
                    break
                result = domain.evaluate(hypothesis, level.fidelity_id, seed + stage * 1000 + index, step=index)
                cost, best = self._record(trace, result, cost, best, high.fidelity_id)
                scored.append((result.score, hypothesis))
            keep = max(1, len(scored) // 3)
            active = [hypothesis for _, hypothesis in sorted(scored, reverse=True, key=lambda item: item[0])[:keep]]
            if not active:
                break
        return trace


class SuccessiveHalving(Hyperband):
    name = "SuccessiveHalving"


class MultiFidelityBO(Baseline):
    name = "MultiFidelityBO"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        low, medium, high = sorted(domain.fidelity_levels(), key=lambda level: level.cost)
        cost = best = 0.0
        low_scores: dict[str, float] = {}
        hypotheses = self._pool(domain, seed)
        for index, hypothesis in enumerate(hypotheses):
            if cost + low.cost > budget:
                break
            result = domain.evaluate(hypothesis, low.fidelity_id, seed + index, step=index)
            low_scores[hypothesis.hypothesis_id] = result.score
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
        candidates = sorted(
            hypotheses,
            key=lambda hypothesis: low_scores.get(hypothesis.hypothesis_id, 0.0),
            reverse=True,
        )[: max(3, len(hypotheses) // 3)]
        medium_scores = []
        for index, hypothesis in enumerate(candidates):
            if cost + medium.cost > budget:
                break
            result = domain.evaluate(hypothesis, medium.fidelity_id, seed + 500 + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
            calibrated = 0.25 * low_scores[hypothesis.hypothesis_id] + 0.75 * result.score
            medium_scores.append((calibrated, hypothesis))
        for index, (_, hypothesis) in enumerate(sorted(medium_scores, reverse=True, key=lambda item: item[0])):
            if cost + high.cost > budget or trace.high_fidelity_evaluations >= high_fidelity_limit:
                break
            result = domain.evaluate(hypothesis, high.fidelity_id, seed + 900 + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
        return trace


class SingleFidelityTTTLow(Baseline):
    name = "SingleFidelityTTTLow"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        del high_fidelity_limit
        trace = BaselineTrace(self.name)
        low = min(domain.fidelity_levels(), key=lambda level: level.cost)
        high_id = max(domain.fidelity_levels(), key=lambda level: level.cost).fidelity_id
        cost = best = 0.0
        incumbent = domain.initial_hypotheses()[0]
        index = 0
        while cost + low.cost <= budget and index < 80:
            candidate = domain.mutate(incumbent, seed + index)
            result = domain.evaluate(candidate, low.fidelity_id, seed + index, step=index)
            if result.score >= 0.5:
                incumbent = candidate
            cost, best = self._record(trace, result, cost, best, high_id)
            index += 1
        return trace


class SingleFidelityTTTHigh(FrozenEvolutionarySearch):
    name = "SingleFidelityTTTHigh"


class ConfirmAllTopK(CheapProxyGreedy):
    name = "ConfirmAllTopK"


class OracleMultiFidelityController(Baseline):
    name = "OracleMultiFidelityController"

    def run(self, domain: FidelityDomain, *, budget: float, high_fidelity_limit: int, seed: int) -> BaselineTrace:
        trace = BaselineTrace(self.name)
        high = max(domain.fidelity_levels(), key=lambda level: level.cost)
        scored = [
            (domain.evaluate(hypothesis, high.fidelity_id, seed + index).score, hypothesis)
            for index, hypothesis in enumerate(self._pool(domain, seed))
        ]
        cost = best = 0.0
        for index, (_, hypothesis) in enumerate(sorted(scored, reverse=True, key=lambda item: item[0])):
            if cost + high.cost > budget or trace.high_fidelity_evaluations >= high_fidelity_limit:
                break
            result = domain.evaluate(hypothesis, high.fidelity_id, seed + 1000 + index, step=index)
            cost, best = self._record(trace, result, cost, best, high.fidelity_id)
        return trace


BASELINES: dict[str, type[Baseline]] = {
    baseline.name: baseline
    for baseline in [
        RandomSearch,
        FrozenEvolutionarySearch,
        CheapProxyGreedy,
        EqualBudgetHighFidelity,
        Hyperband,
        SuccessiveHalving,
        MultiFidelityBO,
        SingleFidelityTTTLow,
        SingleFidelityTTTHigh,
        ConfirmAllTopK,
        OracleMultiFidelityController,
    ]
}


def run_baselines(
    domain: FidelityDomain,
    names: list[str],
    *,
    budget: float,
    high_fidelity_limit: int,
    seed: int,
) -> dict[str, BaselineTrace]:
    traces = {}
    for name in names:
        if name not in BASELINES:
            raise ValueError(f"Unknown baseline {name}")
        traces[name] = BASELINES[name]().run(
            domain,
            budget=budget,
            high_fidelity_limit=high_fidelity_limit,
            seed=seed,
        )
    return traces
