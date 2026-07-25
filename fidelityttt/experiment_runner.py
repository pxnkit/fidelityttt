from __future__ import annotations

import time

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


class ExperimentRunner:
    def __init__(self, domain: FidelityDomain, timeout_seconds: float = 10.0):
        self.domain = domain
        self.timeout_seconds = timeout_seconds

    def run_experiment(
        self,
        hypothesis: Hypothesis,
        fidelity_level: FidelityLevel,
        seed: int,
        *,
        replicate_index: int = 0,
        step: int = 0,
    ) -> ExperimentResult:
        started = time.perf_counter()
        try:
            result = self.domain.evaluate(
                hypothesis,
                fidelity_level.fidelity_id,
                seed,
                replicate_index=replicate_index,
                step=step,
            )
            elapsed = time.perf_counter() - started
            if elapsed > self.timeout_seconds:
                result.passed_validity = False
                result.error_message = f"Experiment exceeded {self.timeout_seconds:.1f}s timeout"
            result.runtime_seconds = max(result.runtime_seconds, elapsed)
            return result
        except Exception as error:
            elapsed = time.perf_counter() - started
            return ExperimentResult(
                result_id=make_id(
                    "res",
                    hypothesis.hypothesis_id,
                    fidelity_level.fidelity_id,
                    seed,
                    replicate_index,
                    "error",
                ),
                hypothesis_id=hypothesis.hypothesis_id,
                fidelity_id=fidelity_level.fidelity_id,
                score=0.0,
                raw_metrics={},
                passed_validity=False,
                runtime_seconds=elapsed,
                cost=fidelity_level.cost,
                seed=seed,
                replicate_index=replicate_index,
                error_message=f"{type(error).__name__}: {error}",
                created_at_step=step,
            )

