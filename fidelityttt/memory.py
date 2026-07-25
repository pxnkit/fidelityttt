from __future__ import annotations

from collections import defaultdict
from statistics import mean

import networkx as nx

from fidelityttt.schemas import (
    ControllerDecision,
    ExperimentResult,
    FidelityLevel,
    Hypothesis,
    PolicyUpdate,
)
from fidelityttt.storage import RunStore


class DiscoveryMemory:
    def __init__(self, levels: list[FidelityLevel], store: RunStore | None = None):
        self.levels = {level.fidelity_id: level for level in levels}
        ordered = sorted(levels, key=lambda level: level.cost)
        self.low_id = ordered[0].fidelity_id
        self.medium_id = ordered[1].fidelity_id
        self.high_id = ordered[-1].fidelity_id
        self.store = store
        self.hypotheses: dict[str, Hypothesis] = {}
        self.results: list[ExperimentResult] = []
        self.decisions: list[ControllerDecision] = []
        self.policy_updates: list[PolicyUpdate] = []
        self.lineage = nx.DiGraph()

    def add_hypothesis(self, hypothesis: Hypothesis) -> None:
        if hypothesis.hypothesis_id in self.hypotheses:
            return
        self.hypotheses[hypothesis.hypothesis_id] = hypothesis
        self.lineage.add_node(hypothesis.hypothesis_id)
        if hypothesis.parent_id:
            self.lineage.add_edge(hypothesis.parent_id, hypothesis.hypothesis_id)
        if self.store:
            self.store.append("hypothesis", hypothesis)

    def add_result(self, result: ExperimentResult) -> None:
        self.results.append(result)
        hypothesis = self.hypotheses[result.hypothesis_id]
        scores = [
            item.score
            for item in self.results
            if item.hypothesis_id == result.hypothesis_id
            and item.fidelity_id == result.fidelity_id
            and item.passed_validity
        ]
        best = max(scores, default=None)
        if result.fidelity_id == self.low_id:
            hypothesis.best_low_score = best
        elif result.fidelity_id == self.medium_id:
            hypothesis.best_medium_score = best
        elif result.fidelity_id == self.high_id:
            hypothesis.best_high_score = best
        hypothesis.validity_status = "valid" if result.passed_validity else "invalid"
        if self.store:
            self.store.append("result", result)

    def add_decision(self, decision: ControllerDecision) -> None:
        self.decisions.append(decision)
        if self.store:
            self.store.append("decision", decision)

    def add_policy_update(self, update: PolicyUpdate) -> None:
        self.policy_updates.append(update)
        if self.store:
            self.store.append("policy_update", update)

    def results_for(
        self,
        hypothesis_id: str,
        fidelity_id: str | None = None,
    ) -> list[ExperimentResult]:
        return [
            result
            for result in self.results
            if result.hypothesis_id == hypothesis_id
            and (fidelity_id is None or result.fidelity_id == fidelity_id)
        ]

    def observed_scores(self, hypothesis_id: str) -> dict[str, float]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for result in self.results_for(hypothesis_id):
            if result.passed_validity:
                grouped[result.fidelity_id].append(result.score)
        return {
            fidelity_id: mean(scores)
            for fidelity_id, scores in grouped.items()
            if scores
        }

    def best_verified(self) -> tuple[Hypothesis | None, float]:
        verified = [
            hypothesis
            for hypothesis in self.hypotheses.values()
            if hypothesis.best_high_score is not None
        ]
        if not verified:
            return None, 0.0
        best = max(verified, key=lambda hypothesis: hypothesis.best_high_score or 0.0)
        return best, float(best.best_high_score or 0.0)

    def paired_scores(self) -> list[tuple[Hypothesis, float | None, float | None, float]]:
        pairs = []
        for hypothesis in self.hypotheses.values():
            observed = self.observed_scores(hypothesis.hypothesis_id)
            if self.high_id in observed:
                pairs.append(
                    (
                        hypothesis,
                        observed.get(self.low_id),
                        observed.get(self.medium_id),
                        observed[self.high_id],
                    )
                )
        return pairs

    def replicate_count(self, hypothesis_id: str, fidelity_id: str) -> int:
        return len(self.results_for(hypothesis_id, fidelity_id))

    def snapshot(self) -> dict[str, object]:
        best, best_score = self.best_verified()
        return {
            "hypotheses": len(self.hypotheses),
            "results": len(self.results),
            "decisions": len(self.decisions),
            "policy_updates": len(self.policy_updates),
            "best_verified_hypothesis": best.hypothesis_id if best else None,
            "best_verified_score": best_score,
        }

