from __future__ import annotations

import argparse
import json
from pathlib import Path

from fidelityttt.storage import resolve_run_dir


def evaluate_run(run_dir: str | Path) -> dict:
    resolved = resolve_run_dir(run_dir)
    metrics_path = resolved / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"No metrics.json found in {resolved}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    required = {
        "best_verified_score",
        "simple_regret",
        "total_cost",
        "high_fidelity_evaluations",
        "proxy_exploitation_rate",
        "calibration_error",
    }
    missing = required - set(metrics)
    if missing:
        raise ValueError(f"Metrics file is missing {sorted(missing)}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved FidelityTTT artifacts")
    parser.add_argument("--run-dir", default="runs/latest")
    args = parser.parse_args()
    metrics = evaluate_run(args.run_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

