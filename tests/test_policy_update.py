from __future__ import annotations

from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.policy_update import ConfidenceWeightedUpdateGate
from fidelityttt.proxy_bias import ProxyBiasModel


def test_update_gate_downweights_low_fidelity_outlier() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    trap = domain.initial_hypotheses()[1]
    memory.add_hypothesis(trap)
    low = domain.evaluate(trap, memory.low_id, seed=5)
    medium = domain.evaluate(trap, memory.medium_id, seed=5)
    high = domain.evaluate(trap, memory.high_id, seed=5)
    for result in (low, medium, high):
        memory.add_result(result)
    model = ProxyBiasModel()
    model.fit(memory)
    gate = ConfidenceWeightedUpdateGate()
    low_weight = gate.result_weight(low, memory, model)
    high_weight = gate.result_weight(high, memory, model)
    assert low_weight < high_weight
    assert low_weight < 0.2

