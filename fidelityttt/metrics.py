from __future__ import annotations

from collections import defaultdict

import numpy as np

from fidelityttt.memory import DiscoveryMemory
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.reproducibility import ReproducibilityChecker
from fidelityttt.schemas import BudgetState, RunMetrics


def compute_metrics(
    memory: DiscoveryMemory,
    budget: BudgetState,
    bias_model: ProxyBiasModel,
    oracle_best: float | None,
    wall_clock_seconds: float,
) -> RunMetrics:
    _, best_high = memory.best_verified()
    paired = memory.paired_scores()
    exploiters = 0
    proxy_candidates = 0
    confirmed_good = 0
    confirmed_total = 0
    known_good = 0
    known_good_confirmed = 0
    for _, low, _, high in paired:
        if low is not None and low >= 0.72:
            proxy_candidates += 1
            if high < 0.48:
                exploiters += 1
        if high >= 0.7:
            known_good += 1
            known_good_confirmed += 1
        confirmed_total += 1
        if high >= 0.65:
            confirmed_good += 1
    reports = []
    for hypothesis in memory.hypotheses.values():
        results = memory.results_for(hypothesis.hypothesis_id, memory.high_id)
        if results:
            reports.append(
                ReproducibilityChecker().assess(results, is_high_fidelity=True)
            )
    reproducible = [
        report
        for report in reports
        if report.status in {"replicated", "high-fidelity verified"}
    ]
    updates = memory.policy_updates
    accepted = [update for update in updates if update.accepted]
    update_harm = sum(
        abs(update.validation_delta)
        for update in accepted
        if update.validation_delta < 0
    )
    simple_regret = (
        max(0.0, float(oracle_best) - best_high)
        if oracle_best is not None
        else max(0.0, 1.0 - best_high)
    )
    return RunMetrics(
        best_high_fidelity_score=best_high,
        best_verified_score=best_high,
        simple_regret=simple_regret,
        total_cost=budget.spent,
        high_fidelity_evaluations=budget.high_fidelity_used,
        proxy_exploitation_rate=exploiters / max(1, proxy_candidates),
        calibration_error=bias_model.calibration_error(memory),
        confirmation_precision=confirmed_good / max(1, confirmed_total),
        confirmation_recall=known_good_confirmed / max(1, known_good),
        reproducibility_pass_rate=len(reproducible) / max(1, len(reports)),
        wall_clock_seconds=wall_clock_seconds,
        policy_update_harm=update_harm,
        update_acceptance_rate=len(accepted) / max(1, len(updates)),
    )


def reward_weight_distribution(memory: DiscoveryMemory) -> dict[str, float]:
    weighted: dict[str, list[float]] = defaultdict(list)
    by_result = {result.result_id: result for result in memory.results}
    for update in memory.policy_updates:
        for result_id, weight in update.reward_weights.items():
            result = by_result.get(result_id)
            if result:
                weighted[result.fidelity_id].append(weight)
    return {
        fidelity_id: float(np.mean(values))
        for fidelity_id, values in weighted.items()
    }


def best_verified_curve(memory: DiscoveryMemory) -> list[dict[str, float]]:
    cost = 0.0
    best = 0.0
    curve = []
    for result in memory.results:
        cost += result.cost
        if result.fidelity_id == memory.high_id and result.passed_validity:
            best = max(best, result.score)
        curve.append({"cost": cost, "best_verified": best})
    return curve

