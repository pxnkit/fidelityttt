from __future__ import annotations

from fidelityttt.controller import BayesianController
from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.schemas import BudgetState


def test_controller_returns_affordable_explained_decision() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    for hypothesis in domain.initial_hypotheses():
        memory.add_hypothesis(hypothesis)
    budget = BudgetState(total=30, high_fidelity_limit=2)
    decision = BayesianController().choose(
        step=0,
        memory=memory,
        bias_model=ProxyBiasModel(),
        budget=budget,
    )
    assert decision.action_type == "test"
    assert decision.hypothesis_id in memory.hypotheses
    assert decision.fidelity_id == memory.low_id
    assert decision.explanation
    assert decision.score_terms


def test_budget_accounting_is_exact() -> None:
    domain = FidelityBench.create("synthetic")
    low, _, high = sorted(domain.fidelity_levels(), key=lambda item: item.cost)
    budget = BudgetState(total=20, high_fidelity_limit=1)
    budget.charge(low)
    budget.charge(high)
    assert budget.spent == low.cost + high.cost
    assert budget.remaining == 20 - low.cost - high.cost
    assert budget.high_fidelity_used == 1
    assert not budget.can_afford(high)

