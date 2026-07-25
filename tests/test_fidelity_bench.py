from __future__ import annotations

from fidelityttt.fidelity_bench import FidelityBench


def test_every_domain_exposes_three_fidelities() -> None:
    for name in FidelityBench.names():
        domain = FidelityBench.create(name)
        levels = domain.fidelity_levels()
        assert len(levels) >= 3
        assert sum(level.is_confirmatory for level in levels) >= 1


def test_synthetic_is_deterministic_for_fixed_seed() -> None:
    domain = FidelityBench.create("synthetic")
    hypothesis = domain.initial_hypotheses()[0]
    first = domain.evaluate(hypothesis, "low_proxy", seed=17)
    second = domain.evaluate(hypothesis, "low_proxy", seed=17)
    assert first.score == second.score
    assert first.raw_metrics == second.raw_metrics


def test_synthetic_contains_a_proxy_trap() -> None:
    domain = FidelityBench.create("synthetic")
    trap = next(
        hypothesis
        for hypothesis in domain.initial_hypotheses()
        if abs(float(hypothesis.features["x"]) + 2.15) < 0.01
    )
    low = domain.evaluate(trap, "low_proxy", seed=3)
    high = domain.evaluate(trap, "high_reference", seed=3)
    assert low.score > 0.75
    assert low.score - high.score > 0.45

