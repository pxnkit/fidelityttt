from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from fidelityttt.engine import DiscoveryEngine


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Config must contain a YAML mapping")
    return config


def create_run_dir(base: str | Path = "runs") -> Path:
    base_path = Path(base)
    base_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = base_path / stamp
    suffix = 1
    while run_dir.exists():
        run_dir = base_path / f"{stamp}-{suffix}"
        suffix += 1
    run_dir.mkdir()
    (base_path / "latest.json").write_text(
        json.dumps({"run_dir": str(run_dir.resolve())}, indent=2),
        encoding="utf-8",
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a FidelityTTT experiment")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--run-dir", help="Optional output directory")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else create_run_dir()
    engine = DiscoveryEngine(config, run_dir=run_dir)
    try:
        metrics = engine.run()
        print(json.dumps(metrics.model_dump(mode="json"), indent=2))
        print(f"Run artifacts: {run_dir.resolve()}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

