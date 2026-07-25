from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from fidelityttt.baselines import BaselineTrace
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.metrics import best_verified_curve


def verified_reward_figure(
    memory: DiscoveryMemory,
    baselines: dict[str, BaselineTrace] | None = None,
) -> go.Figure:
    curve = pd.DataFrame(best_verified_curve(memory))
    figure = px.line(
        curve,
        x="cost",
        y="best_verified",
        labels={"cost": "Total cost", "best_verified": "Best verified reward"},
    )
    for name, trace in (baselines or {}).items():
        figure.add_trace(
            go.Scatter(
                x=trace.costs,
                y=trace.best_verified,
                mode="lines",
                name=name,
            )
        )
    figure.update_layout(template="plotly_dark", legend_title_text="")
    return figure


def proxy_calibration_figure(memory: DiscoveryMemory) -> go.Figure:
    rows = []
    for hypothesis, low, medium, high in memory.paired_scores():
        rows.append(
            {
                "hypothesis": hypothesis.hypothesis_id,
                "low": low,
                "medium": medium,
                "high": high,
                "risk": hypothesis.proxy_exploitation_risk,
            }
        )
    if not rows:
        return go.Figure().update_layout(template="plotly_dark")
    frame = pd.DataFrame(rows)
    figure = px.scatter(
        frame,
        x="low",
        y="high",
        color="risk",
        hover_name="hypothesis",
        color_continuous_scale="Turbo",
    )
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal calibration")
    )
    figure.update_layout(template="plotly_dark")
    return figure

