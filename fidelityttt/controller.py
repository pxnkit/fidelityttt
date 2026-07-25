from __future__ import annotations

from dataclasses import dataclass

from fidelityttt.bayes import expected_improvement, information_gain
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.schemas import BudgetState, ControllerDecision, FidelityLevel, Hypothesis, make_id


@dataclass
class _CandidateAction:
    hypothesis: Hypothesis
    fidelity: FidelityLevel
    action_type: str
    total: float
    terms: dict[str, float]
    mean: float
    uncertainty: float
    risk: float


class BayesianController:
    def __init__(
        self,
        *,
        lambda_cost: float = 0.4,
        lambda_risk: float = 1.0,
        lambda_time: float = 0.05,
    ):
        self.lambda_cost = lambda_cost
        self.lambda_risk = lambda_risk
        self.lambda_time = lambda_time

    def choose(
        self,
        *,
        step: int,
        memory: DiscoveryMemory,
        bias_model: ProxyBiasModel,
        budget: BudgetState,
    ) -> ControllerDecision:
        _, incumbent = memory.best_verified()
        actions: list[_CandidateAction] = []
        ordered_levels = sorted(memory.levels.values(), key=lambda level: level.cost)
        reliability = {
            ordered_levels[0].fidelity_id: 0.2,
            ordered_levels[1].fidelity_id: 0.58,
            ordered_levels[-1].fidelity_id: 0.96,
        }
        for hypothesis in memory.hypotheses.values():
            observed = memory.results_for(hypothesis.hypothesis_id)
            scores = memory.observed_scores(hypothesis.hypothesis_id)
            mean, uncertainty = bias_model.predict_high(
                hypothesis,
                observed,
                low_id=memory.low_id,
                medium_id=memory.medium_id,
            )
            risk = bias_model.proxy_exploitation_risk(
                hypothesis,
                observed,
                low_id=memory.low_id,
                medium_id=memory.medium_id,
            )
            hypothesis.posterior_mean_high = mean
            hypothesis.posterior_uncertainty = uncertainty
            hypothesis.proxy_exploitation_risk = risk
            for level in ordered_levels:
                if not budget.can_afford(level):
                    continue
                already_observed = level.fidelity_id in scores
                replicate_count = memory.replicate_count(
                    hypothesis.hypothesis_id,
                    level.fidelity_id,
                )
                if already_observed:
                    competitive = (
                        hypothesis.best_high_score is not None
                        and hypothesis.best_high_score >= max(0.62, incumbent - 0.06)
                    )
                    unresolved = uncertainty >= 0.055 or risk >= 0.32
                    if not (
                        level.is_confirmatory
                        and replicate_count < 2
                        and competitive
                        and unresolved
                    ):
                        continue
                if level.fidelity_id == memory.medium_id and memory.low_id not in scores:
                    continue
                if level.is_confirmatory and memory.medium_id not in scores:
                    continue
                action_type = (
                    "replicate"
                    if already_observed
                    else "confirm"
                    if level.is_confirmatory
                    else "test"
                )
                improvement = expected_improvement(mean, uncertainty, incumbent)
                info = information_gain(uncertainty, reliability[level.fidelity_id])
                confirmation = 0.0
                if level.is_confirmatory:
                    confirmation = 0.28 + 0.48 * risk + 0.32 * max(0.0, mean - incumbent)
                policy_value = 0.13 * mean * reliability[level.fidelity_id]
                exploration = 0.22 if level.fidelity_id == memory.low_id else 0.0
                if action_type == "replicate":
                    exploration = 0.08 + 0.22 * uncertainty
                cost_penalty = self.lambda_cost * level.cost / max(1.0, budget.total)
                risk_penalty = self.lambda_risk * risk * (
                    0.45 if level.is_confirmatory else 0.75 if level.fidelity_id == memory.medium_id else 1.0
                )
                time_penalty = self.lambda_time * level.expected_latency
                total = (
                    improvement
                    + 0.18 * info
                    + confirmation
                    + policy_value
                    + exploration
                    - cost_penalty
                    - risk_penalty
                    - time_penalty
                )
                actions.append(
                    _CandidateAction(
                        hypothesis=hypothesis,
                        fidelity=level,
                        action_type=action_type,
                        total=total,
                        terms={
                            "expected_improvement": improvement,
                            "information_gain": 0.18 * info,
                            "confirmation_value": confirmation,
                            "policy_update_value": policy_value,
                            "exploration_bonus": exploration,
                            "cost_penalty": -cost_penalty,
                            "proxy_risk_penalty": -risk_penalty,
                            "time_penalty": -time_penalty,
                        },
                        mean=mean,
                        uncertainty=uncertainty,
                        risk=risk,
                    )
                )
        if not actions:
            return ControllerDecision(
                decision_id=make_id("dec", step, "stop"),
                step=step,
                action_type="stop",
                budget_remaining=budget.remaining,
                explanation="No valid experiment remains within the cost and high-fidelity budgets",
            )
        selected = max(actions, key=lambda action: (action.total, -action.fidelity.cost))
        explanation = (
            f"Selected {selected.fidelity.name} for {selected.hypothesis.hypothesis_id}. "
            f"Predicted reference reward is {selected.mean:.3f} with uncertainty "
            f"{selected.uncertainty:.3f}. Proxy risk is {selected.risk:.3f}."
        )
        return ControllerDecision(
            decision_id=make_id(
                "dec",
                step,
                selected.hypothesis.hypothesis_id,
                selected.fidelity.fidelity_id,
                selected.action_type,
            ),
            step=step,
            action_type=selected.action_type,
            hypothesis_id=selected.hypothesis.hypothesis_id,
            fidelity_id=selected.fidelity.fidelity_id,
            score_total=selected.total,
            score_terms=selected.terms,
            budget_remaining=budget.remaining,
            expected_information_value=selected.terms["information_gain"],
            expected_policy_update_value=selected.terms["policy_update_value"],
            confirmation_value=selected.terms["confirmation_value"],
            proxy_exploitation_penalty=-selected.terms["proxy_risk_penalty"],
            explanation=explanation,
        )
