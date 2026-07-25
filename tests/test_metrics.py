from __future__ import annotations

from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.engine import DiscoveryEngine
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.metrics import compute_metrics
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.schemas import BudgetState


def test_metrics_never_report_proxy_score_as_verified() -> None:
    domain = FidelityBench.create("synthetic")
    memory = DiscoveryMemory(domain.fidelity_levels())
    hypothesis = domain.initial_hypotheses()[1]
    memory.add_hypothesis(hypothesis)
    low = domain.evaluate(hypothesis, memory.low_id, seed=4)
    memory.add_result(low)
    metrics = compute_metrics(
        memory,
        BudgetState(total=20, spent=low.cost, high_fidelity_limit=1),
        ProxyBiasModel(),
        domain.oracle_best_score(),
        wall_clock_seconds=0.1,
    )
    assert low.score > 0.7
    assert metrics.best_verified_score == 0.0


def test_seeded_fidelityttt_run_beats_required_synthetic_baselines(tmp_path) -> None:
    config = {
        "seed": 11,
        "domain": "synthetic",
        "steps": 100,
        "budget": {"total_cost": 180, "high_fidelity_evals": 12},
        "controller": {
            "lambda_cost": 0.35,
            "lambda_risk": 1.1,
            "lambda_time": 0.04,
        },
        "proposal_interval": 6,
        "policy_update_interval": 5,
        "max_hypotheses": 40,
        "run_baselines": True,
        "baselines": [
            "CheapProxyGreedy",
            "MultiFidelityBO",
            "SingleFidelityTTTHigh",
        ],
    }
    engine = DiscoveryEngine(config, run_dir=tmp_path)
    try:
        metrics = engine.run()
        baseline_scores = {
            name: trace.final_score
            for name, trace in engine.baseline_traces.items()
        }
    finally:
        engine.close()
    assert metrics.best_verified_score > baseline_scores["CheapProxyGreedy"]
    assert metrics.best_verified_score > baseline_scores["MultiFidelityBO"]
    assert metrics.best_verified_score > baseline_scores["SingleFidelityTTTHigh"]
