from __future__ import annotations

import html
import json
from pathlib import Path

from fidelityttt.baselines import BaselineTrace
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.metrics import best_verified_curve
from fidelityttt.schemas import RunMetrics


def write_dashboard_snapshot(
    run_dir: str | Path,
    memory: DiscoveryMemory,
    metrics: RunMetrics,
    baselines: dict[str, BaselineTrace],
) -> Path:
    run_path = Path(run_dir)
    baseline_rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td>{trace.final_score:.4f}</td>"
        f"<td>{trace.high_fidelity_evaluations}</td></tr>"
        for name, trace in baselines.items()
    )
    recent = memory.decisions[-12:]
    decision_rows = "\n".join(
        f"<tr><td>{decision.step}</td><td>{decision.action_type}</td>"
        f"<td>{html.escape(decision.hypothesis_id or '-')}</td>"
        f"<td>{html.escape(decision.fidelity_id or '-')}</td>"
        f"<td>{html.escape(decision.explanation)}</td></tr>"
        for decision in recent
    )
    payload = json.dumps(best_verified_curve(memory))
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>FidelityTTT run snapshot</title>
  <style>
    body {{ margin: 0; padding: 32px; background: #09100f; color: #edf5ed;
      font: 15px/1.55 ui-monospace, SFMono-Regular, Consolas, monospace }}
    h1, h2 {{ font-family: Inter, system-ui, sans-serif }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); gap: 12px }}
    .card {{ background: #111a18; border: 1px solid #263b36; border-radius: 14px; padding: 18px }}
    .value {{ color: #d7ff72; font-size: 28px; font-weight: 700 }}
    table {{ width: 100%; border-collapse: collapse; background: #111a18 }}
    th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #263b36 }}
    th {{ color: #7cdcc1 }}
  </style>
</head>
<body>
  <h1>FidelityTTT run snapshot</h1>
  <div class="grid">
    <div class="card"><div>Best verified</div><div class="value">{metrics.best_verified_score:.4f}</div></div>
    <div class="card"><div>Total cost</div><div class="value">{metrics.total_cost:.1f}</div></div>
    <div class="card"><div>Simple regret</div><div class="value">{metrics.simple_regret:.4f}</div></div>
    <div class="card"><div>Proxy exploitation</div><div class="value">{metrics.proxy_exploitation_rate:.1%}</div></div>
  </div>
  <h2>Budget-matched baselines</h2>
  <table><thead><tr><th>Method</th><th>Best verified</th><th>High evaluations</th></tr></thead>
  <tbody>{baseline_rows}</tbody></table>
  <h2>Recent decisions</h2>
  <table><thead><tr><th>Step</th><th>Action</th><th>Hypothesis</th><th>Fidelity</th><th>Reason</th></tr></thead>
  <tbody>{decision_rows}</tbody></table>
  <script type="application/json" id="verified-curve">{payload}</script>
</body>
</html>
"""
    output = run_path / "dashboard_snapshot.html"
    output.write_text(document, encoding="utf-8")
    return output

