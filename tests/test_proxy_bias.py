from __future__ import annotations

from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.proxy_bias import ProxyBiasModel


def test_proxy_model_learns_from_paired_results() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    hypotheses = domain.initial_hypotheses()
    for hypothesis in hypotheses:
        memory.add_hypothesis(hypothesis)
        for fidelity_id in (memory.low_id, memory.medium_id, memory.high_id):
            memory.add_result(domain.evaluate(hypothesis, fidelity_id, seed=19))
    model = ProxyBiasModel(seed=1)
    model.fit(memory)
    held = domain.random_hypothesis(91)
    memory.add_hypothesis(held)
    low = domain.evaluate(held, memory.low_id, seed=91)
    medium = domain.evaluate(held, memory.medium_id, seed=91)
    prediction, uncertainty = model.predict_high(
        held,
        [low, medium],
        low_id=memory.low_id,
        medium_id=memory.medium_id,
    )
    actual = domain.evaluate(held, memory.high_id, seed=91).score
    assert abs(prediction - actual) < 0.35
    assert 0.0 < uncertainty < 0.5


def test_proxy_risk_flags_low_medium_disagreement() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    trap = domain.initial_hypotheses()[1]
    memory.add_hypothesis(trap)
    low = domain.evaluate(trap, memory.low_id, seed=7)
    medium = domain.evaluate(trap, memory.medium_id, seed=7)
    model = ProxyBiasModel()
    risk = model.proxy_exploitation_risk(
        trap,
        [low, medium],
        low_id=memory.low_id,
        medium_id=memory.medium_id,
    )
    assert risk > 0.25

