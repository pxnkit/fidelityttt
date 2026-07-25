from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from fidelityttt.schemas import ArtifactModel


class RunStore:
    """Append-only JSONL artifacts with a queryable SQLite mirror."""

    _files = {
        "hypothesis": "hypotheses.jsonl",
        "fidelity_level": "fidelity_levels.jsonl",
        "result": "results.jsonl",
        "decision": "decisions.jsonl",
        "policy_update": "policy_updates.jsonl",
        "proxy_bias_snapshot": "proxy_bias_snapshots.jsonl",
    }

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "run.sqlite"
        self._connection = sqlite3.connect(self.db_path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                artifact_id TEXT NOT NULL,
                step INTEGER,
                payload TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_artifacts_kind ON artifacts(kind)"
        )
        self._connection.commit()

    def write_config(self, config: dict[str, Any]) -> None:
        (self.run_dir / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )

    def append(self, kind: str, artifact: ArtifactModel | dict[str, Any]) -> None:
        payload = (
            artifact.model_dump(mode="json")
            if isinstance(artifact, ArtifactModel)
            else artifact
        )
        artifact_id = next(
            (
                str(value)
                for key, value in payload.items()
                if key.endswith("_id") and value is not None
            ),
            f"{kind}-{self._count(kind)}",
        )
        step = payload.get("step", payload.get("created_at_step"))
        serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
        filename = self._files[kind]
        with (self.run_dir / filename).open("a", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
        self._connection.execute(
            "INSERT INTO artifacts(kind, artifact_id, step, payload) VALUES (?, ?, ?, ?)",
            (kind, artifact_id, step, serialized),
        )
        self._connection.commit()

    def write_json(self, filename: str, payload: dict[str, Any]) -> None:
        (self.run_dir / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )

    def read(self, kind: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT payload FROM artifacts WHERE kind = ? ORDER BY sequence",
            (kind,),
        ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def _count(self, kind: str) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM artifacts WHERE kind = ?",
            (kind,),
        ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def resolve_run_dir(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.name != "latest" or candidate.exists():
        return candidate
    pointer = candidate.parent / "latest.json"
    if pointer.exists():
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        return Path(payload["run_dir"])
    return candidate

