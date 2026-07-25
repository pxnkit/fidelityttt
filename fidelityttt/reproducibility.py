from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fidelityttt.schemas import ExperimentResult


@dataclass
class ReproducibilityReport:
    status: str
    mean: float
    standard_deviation: float
    confidence_interval: tuple[float, float]
    validity_consistent: bool


class ReproducibilityChecker:
    def assess(
        self,
        results: list[ExperimentResult],
        *,
        is_high_fidelity: bool = False,
    ) -> ReproducibilityReport:
        if not results:
            return ReproducibilityReport("unconfirmed", 0.0, 0.0, (0.0, 0.0), False)
        scores = np.asarray([result.score for result in results], dtype=float)
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        half_width = 1.96 * std / max(1.0, np.sqrt(len(scores)))
        validity_consistent = len({result.passed_validity for result in results}) == 1
        if not validity_consistent or std > 0.12:
            status = "failed replication"
        elif is_high_fidelity and len(results) >= 2:
            status = "high-fidelity verified"
        elif len(results) >= 2 and std <= 0.06:
            status = "replicated"
        else:
            status = "weakly confirmed"
        return ReproducibilityReport(
            status=status,
            mean=mean,
            standard_deviation=std,
            confidence_interval=(mean - half_width, mean + half_width),
            validity_consistent=validity_consistent,
        )

