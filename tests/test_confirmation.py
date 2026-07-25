from __future__ import annotations

from fidelityttt.confirmation import ConfirmationScheduler
from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.schemas import BudgetState


def test_confirmation_scheduler_promotes_suspicious_proxy_winner() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    trap = domain.initial_hypotheses()[1]
    memory.add_hypothesis(trap)
    memory.add_result(domain.evaluate(trap, memory.low_id, seed=7))
    memory.add_result(domain.evaluate(trap, memory.medium_id, seed=7))
    trap.posterior_mean_high = 0.68
    trap.posterior_uncertainty = 0.22
    trap.proxy_exploitation_risk = 0.9
    queue = ConfirmationScheduler().select_confirmation_candidates(
        memory,
        BudgetState(total=50, high_fidelity_limit=3),
    )
    assert queue
    assert queue[0].hypothesis_id == trap.hypothesis_id
    assert queue[0].fidelity_id == memory.high_id

