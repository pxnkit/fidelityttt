from __future__ import annotations

import pytest

from fidelityttt.baselines import BASELINES
from fidelityttt.fidelity_bench import FidelityBench


@pytest.mark.parametrize("baseline_name", sorted(BASELINES))
def test_baselines_run_without_crashing(baseline_name: str) -> None:
    domain = FidelityBench.create("synthetic")
    trace = BASELINES[baseline_name]().run(
        domain,
        budget=36,
        high_fidelity_limit=2,
        seed=13,
    )
    assert trace.name == baseline_name
    assert len(trace.costs) == len(trace.best_verified)
    assert all(cost <= 36 + 1e-8 for cost in trace.costs)

