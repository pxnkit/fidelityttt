from __future__ import annotations

from collections import defaultdict

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.schemas import Hypothesis, PolicyUpdate


class ProposalPolicy:
    """Versioned deterministic proposal policy with reward-weighted family scores."""

    def __init__(self, domain: FidelityDomain):
        self.domain = domain
        self.version_number = 0
        self.family_scores: dict[str, float] = defaultdict(float)

    @property
    def version(self) -> str:
        return f"heuristic-v{self.version_number}"

    def propose(
        self,
        problem_context: dict[str, object],
        memory: DiscoveryMemory,
        n: int,
        seed: int,
    ) -> list[Hypothesis]:
        del problem_context
        proposals = []
        for offset in range(n):
            hypothesis = self.domain.random_hypothesis(seed + offset * 104729)
            hypothesis.proposal_policy_version = self.version
            proposals.append(hypothesis)
        return proposals

    def mutate(
        self,
        hypothesis: Hypothesis,
        memory: DiscoveryMemory,
        seed: int,
    ) -> Hypothesis:
        del memory
        child = self.domain.mutate(hypothesis, seed)
        child.proposal_policy_version = self.version
        return child

    def update(self, policy_update: PolicyUpdate, memory: DiscoveryMemory) -> None:
        if not policy_update.accepted:
            return
        for result_id, weight in policy_update.reward_weights.items():
            match = next((result for result in memory.results if result.result_id == result_id), None)
            if match is None:
                continue
            hypothesis = memory.hypotheses[match.hypothesis_id]
            family = str(hypothesis.features.get("family", "default"))
            self.family_scores[family] += weight * match.score
        self.version_number += 1

