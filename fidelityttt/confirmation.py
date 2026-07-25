from __future__ import annotations

from fidelityttt.memory import DiscoveryMemory
from fidelityttt.schemas import BudgetState, ControllerDecision, make_id


class ConfirmationScheduler:
    def select_confirmation_candidates(
        self,
        memory: DiscoveryMemory,
        budget: BudgetState,
        limit: int = 3,
    ) -> list[ControllerDecision]:
        high = memory.levels[memory.high_id]
        if not budget.can_afford(high):
            return []
        _, incumbent = memory.best_verified()
        ranked = []
        for hypothesis in memory.hypotheses.values():
            if hypothesis.best_high_score is not None or hypothesis.best_low_score is None:
                continue
            predicted = hypothesis.posterior_mean_high or hypothesis.best_medium_score or hypothesis.best_low_score
            risk = hypothesis.proxy_exploitation_risk
            noisy = hypothesis.posterior_uncertainty or 0.2
            changes_incumbent = max(0.0, predicted - incumbent)
            priority = 0.5 * predicted + 0.45 * risk + 0.3 * noisy + changes_incumbent
            ranked.append((priority, hypothesis))
        decisions = []
        for priority, hypothesis in sorted(ranked, reverse=True, key=lambda item: item[0])[:limit]:
            decisions.append(
                ControllerDecision(
                    decision_id=make_id("dec", "queue", hypothesis.hypothesis_id),
                    step=len(memory.decisions),
                    action_type="confirm",
                    hypothesis_id=hypothesis.hypothesis_id,
                    fidelity_id=memory.high_id,
                    score_total=priority,
                    score_terms={"confirmation_priority": priority},
                    budget_remaining=budget.remaining,
                    confirmation_value=priority,
                    proxy_exploitation_penalty=hypothesis.proxy_exploitation_risk,
                    explanation=(
                        "Queued for reference confirmation because it is competitive, "
                        "uncertain, or at risk of exploiting the cheap proxy"
                    ),
                )
            )
        return decisions

