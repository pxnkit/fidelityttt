from __future__ import annotations

import json

from fidelityttt.engine import DiscoveryEngine
from fidelityttt.evaluate import evaluate_run


def test_run_artifacts_can_be_replayed(tmp_path) -> None:
    config = {
        "seed": 2,
        "domain": "synthetic",
        "steps": 24,
        "budget": {"total_cost": 60, "high_fidelity_evals": 4},
        "controller": {"lambda_cost": 0.4, "lambda_risk": 1.0, "lambda_time": 0.05},
        "proposal_interval": 6,
        "policy_update_interval": 4,
        "run_baselines": False,
    }
    engine = DiscoveryEngine(config, run_dir=tmp_path)
    try:
        engine.run()
    finally:
        engine.close()
    metrics = evaluate_run(tmp_path)
    assert metrics["total_cost"] <= 60
    for filename in (
        "config.yaml",
        "hypotheses.jsonl",
        "fidelity_levels.jsonl",
        "results.jsonl",
        "decisions.jsonl",
        "proxy_bias_snapshots.jsonl",
        "metrics.json",
        "dashboard_snapshot.html",
        "run.sqlite",
    ):
        assert (tmp_path / filename).exists()
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics

