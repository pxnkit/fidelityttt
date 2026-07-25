from __future__ import annotations

from collections import Counter

import numpy as np

from fidelityttt.memory import DiscoveryMemory
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.schemas import ExperimentResult, PolicyUpdate, make_id


class ConfidenceWeightedUpdateGate:
    _reliability = {
        "low": 0.26,
        "medium": 0.62,
        "high": 1.0,
    }

    def result_weight(
        self,
        result: ExperimentResult,
        memory: DiscoveryMemory,
        bias_model: ProxyBiasModel,
    ) -> float:
        if not result.passed_validity:
            return 0.0
        if result.fidelity_id == memory.low_id:
            fidelity_reliability = self._reliability["low"]
        elif result.fidelity_id == memory.medium_id:
            fidelity_reliability = self._reliability["medium"]
        else:
            fidelity_reliability = self._reliability["high"]
        hypothesis = memory.hypotheses[result.hypothesis_id]
        observed = memory.results_for(result.hypothesis_id)
        risk = bias_model.proxy_exploitation_risk(
            hypothesis,
            observed,
            low_id=memory.low_id,
            medium_id=memory.medium_id,
        )
        calibration_confidence = max(0.15, 1.0 - bias_model.residual_scale)
        replicate_scores = [
            item.score
            for item in observed
            if item.fidelity_id == result.fidelity_id and item.passed_validity
        ]
        variance = float(np.var(replicate_scores)) if len(replicate_scores) > 1 else 0.02
        reproducibility_confidence = float(np.clip(1.0 - 5.0 * variance, 0.2, 1.0))
        non_exploitation_confidence = max(0.03, 1.0 - risk)
        return float(
            fidelity_reliability
            * calibration_confidence
            * reproducibility_confidence
            * non_exploitation_confidence
        )

    def build_update(
        self,
        *,
        step: int,
        results: list[ExperimentResult],
        memory: DiscoveryMemory,
        bias_model: ProxyBiasModel,
        policy_version: str,
    ) -> PolicyUpdate:
        weights = {
            result.result_id: self.result_weight(result, memory, bias_model)
            for result in results
        }
        fidelity_counts = Counter(result.fidelity_id for result in results)
        total = max(1, sum(fidelity_counts.values()))
        fidelity_mix = {
            fidelity_id: count / total
            for fidelity_id, count in fidelity_counts.items()
        }
        weighted_signal = sum(
            weights[result.result_id] * (result.score - 0.5)
            for result in results
        )
        has_confirmatory = any(
            result.fidelity_id == memory.high_id and result.passed_validity
            for result in results
        )
        accepted = weighted_signal > 0.035 and (
            has_confirmatory or max(weights.values(), default=0.0) >= 0.28
        )
        validation_delta = float(np.clip(weighted_signal / max(1, len(results)), -1, 1))
        reason = (
            "Accepted because calibrated evidence predicts a positive proposal shift"
            if accepted
            else "Skipped because evidence is weak, unconfirmed, invalid, or proxy-sensitive"
        )
        next_version = (
            f"heuristic-v{int(policy_version.rsplit('v', 1)[-1]) + 1}"
            if accepted and policy_version.startswith("heuristic-v")
            else policy_version
        )
        return PolicyUpdate(
            update_id=make_id("upd", step, *sorted(weights)),
            step=step,
            policy_version_before=policy_version,
            policy_version_after=next_version,
            training_result_ids=[result.result_id for result in results],
            reward_weights=weights,
            fidelity_mix=fidelity_mix,
            accepted=accepted,
            reason=reason,
            validation_delta=validation_delta,
        )

