from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

from pydantic import BaseModel, ConfigDict, Field


ActionType = Literal[
    "propose",
    "mutate",
    "test",
    "replicate",
    "confirm",
    "update_policy",
    "skip_update",
    "stop",
]


def make_id(prefix: str, *parts: object) -> str:
    if parts:
        payload = ":".join(str(part) for part in parts)
        return f"{prefix}_{uuid5(NAMESPACE_URL, payload).hex[:12]}"
    return f"{prefix}_{uuid4().hex[:12]}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Hypothesis(ArtifactModel):
    hypothesis_id: str
    domain: str
    representation: str
    parent_id: str | None = None
    proposal_policy_version: str = "heuristic-v0"
    features: dict[str, Any] = Field(default_factory=dict)
    lineage_depth: int = 0
    validity_status: str = "untested"
    best_low_score: float | None = None
    best_medium_score: float | None = None
    best_high_score: float | None = None
    posterior_mean_high: float | None = None
    posterior_uncertainty: float | None = None
    proxy_exploitation_risk: float = 0.0
    created_at_step: int = 0


class FidelityLevel(ArtifactModel):
    fidelity_id: str
    name: str
    domain: str
    cost: float
    expected_latency: float
    noise_level: float
    known_bias_description: str
    is_confirmatory: bool
    runner_name: str


class ExperimentResult(ArtifactModel):
    result_id: str
    hypothesis_id: str
    fidelity_id: str
    score: float
    raw_metrics: dict[str, Any] = Field(default_factory=dict)
    passed_validity: bool
    runtime_seconds: float
    cost: float
    seed: int
    replicate_index: int = 0
    error_message: str | None = None
    created_at_step: int = 0


class ControllerDecision(ArtifactModel):
    decision_id: str
    step: int
    action_type: ActionType
    hypothesis_id: str | None = None
    fidelity_id: str | None = None
    score_total: float = 0.0
    score_terms: dict[str, float] = Field(default_factory=dict)
    budget_remaining: float
    expected_information_value: float = 0.0
    expected_policy_update_value: float = 0.0
    confirmation_value: float = 0.0
    proxy_exploitation_penalty: float = 0.0
    explanation: str


class PolicyUpdate(ArtifactModel):
    update_id: str
    step: int
    policy_version_before: str
    policy_version_after: str
    training_result_ids: list[str]
    reward_weights: dict[str, float]
    fidelity_mix: dict[str, float]
    accepted: bool
    reason: str
    validation_delta: float


class RunMetrics(ArtifactModel):
    best_high_fidelity_score: float = 0.0
    best_verified_score: float = 0.0
    simple_regret: float = 1.0
    total_cost: float = 0.0
    high_fidelity_evaluations: int = 0
    proxy_exploitation_rate: float = 0.0
    calibration_error: float = 0.0
    confirmation_precision: float = 0.0
    confirmation_recall: float = 0.0
    reproducibility_pass_rate: float = 0.0
    wall_clock_seconds: float = 0.0
    policy_update_harm: float = 0.0
    update_acceptance_rate: float = 0.0


class BudgetState(ArtifactModel):
    total: float
    spent: float = 0.0
    high_fidelity_limit: int
    high_fidelity_used: int = 0

    @property
    def remaining(self) -> float:
        return max(0.0, self.total - self.spent)

    def can_afford(self, fidelity: FidelityLevel) -> bool:
        if fidelity.cost > self.remaining + 1e-12:
            return False
        if fidelity.is_confirmatory:
            return self.high_fidelity_used < self.high_fidelity_limit
        return True

    def charge(self, fidelity: FidelityLevel) -> None:
        if not self.can_afford(fidelity):
            raise ValueError(f"Cannot afford fidelity {fidelity.fidelity_id}")
        self.spent += fidelity.cost
        if fidelity.is_confirmatory:
            self.high_fidelity_used += 1

