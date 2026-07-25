from __future__ import annotations

from fidelityttt.reproducibility import ReproducibilityChecker
from fidelityttt.schemas import ExperimentResult


def _result(score: float, index: int) -> ExperimentResult:
    return ExperimentResult(
        result_id=f"r{index}",
        hypothesis_id="h",
        fidelity_id="high",
        score=score,
        raw_metrics={},
        passed_validity=True,
        runtime_seconds=0.1,
        cost=1.0,
        seed=index,
        replicate_index=index,
        created_at_step=index,
    )


def test_reproducibility_checker_detects_noisy_results() -> None:
    report = ReproducibilityChecker().assess(
        [_result(0.1, 0), _result(0.9, 1), _result(0.2, 2)],
        is_high_fidelity=True,
    )
    assert report.status == "failed replication"
    assert report.standard_deviation > 0.12

