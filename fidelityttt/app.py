from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from fidelityttt.engine import DiscoveryEngine
from fidelityttt.run import load_config
from fidelityttt.visualization import proxy_calibration_figure, verified_reward_figure


def _config_from_argv() -> dict:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="configs/live_demo.yaml")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return load_config(args.config)


def _new_engine(config: dict) -> DiscoveryEngine:
    root = Path(tempfile.mkdtemp(prefix="fidelityttt-live-"))
    return DiscoveryEngine(config, run_dir=root)


def main() -> None:
    st.set_page_config(
        page_title="FidelityTTT Lab",
        page_icon="F",
        layout="wide",
    )
    st.title("FidelityTTT Lab")
    st.caption("Calibrated test-time discovery under biased experimental proxies")
    default_config = _config_from_argv()
    with st.sidebar:
        st.header("Run controls")
        domain = st.selectbox(
            "Domain",
            [
                "synthetic",
                "symbolic_regression",
                "algorithm_design",
                "numerical_kernel",
                "materials_surrogate",
            ],
            index=0,
        )
        seed = st.number_input("Seed", min_value=0, value=int(default_config.get("seed", 7)))
        budget = st.slider("Total cost", 40, 400, int(default_config["budget"]["total_cost"]), 10)
        if st.button("Reset", use_container_width=True):
            st.session_state.pop("engine", None)
        if "engine" not in st.session_state:
            config = dict(default_config)
            config["domain"] = domain
            config["seed"] = int(seed)
            config["budget"] = dict(default_config.get("budget", {}))
            config["budget"]["total_cost"] = float(budget)
            config["run_baselines"] = False
            st.session_state.engine = _new_engine(config)
        engine: DiscoveryEngine = st.session_state.engine
        left, right = st.columns(2)
        if left.button("Step once", use_container_width=True):
            engine.step_once()
        if right.button("Run 10", use_container_width=True):
            for _ in range(10):
                if engine.stopped:
                    break
                engine.step_once()
        if st.button("Run to budget", use_container_width=True):
            engine.run()
    engine.metrics = engine.finalize()
    metrics = engine.metrics
    metric_columns = st.columns(5)
    metric_columns[0].metric("Best verified", f"{metrics.best_verified_score:.3f}")
    metric_columns[1].metric("Cost spent", f"{metrics.total_cost:.1f}")
    metric_columns[2].metric("High evaluations", metrics.high_fidelity_evaluations)
    metric_columns[3].metric("Proxy exploitation", f"{metrics.proxy_exploitation_rate:.1%}")
    metric_columns[4].metric("Calibration error", f"{metrics.calibration_error:.3f}")
    tab_lab, tab_bias, tab_policy, tab_compare = st.tabs(
        ["Fidelity ladder", "Proxy bias", "Policy updates", "Baselines"]
    )
    with tab_lab:
        rows = []
        for hypothesis in engine.memory.hypotheses.values():
            rows.append(
                {
                    "id": hypothesis.hypothesis_id,
                    "representation": hypothesis.representation,
                    "low": hypothesis.best_low_score,
                    "medium": hypothesis.best_medium_score,
                    "high": hypothesis.best_high_score,
                    "predicted high": hypothesis.posterior_mean_high,
                    "uncertainty": hypothesis.posterior_uncertainty,
                    "proxy risk": hypothesis.proxy_exploitation_risk,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if engine.memory.decisions:
            decision = engine.memory.decisions[-1]
            st.subheader("Current decision")
            st.info(decision.explanation)
            st.json(decision.score_terms)
        st.plotly_chart(
            verified_reward_figure(engine.memory, engine.baseline_traces),
            use_container_width=True,
        )
    with tab_bias:
        st.plotly_chart(proxy_calibration_figure(engine.memory), use_container_width=True)
        queue = engine.confirmation_scheduler.select_confirmation_candidates(
            engine.memory,
            engine.budget,
        )
        st.subheader("Confirmation queue")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "hypothesis": item.hypothesis_id,
                        "priority": item.confirmation_value,
                        "reason": item.explanation,
                    }
                    for item in queue
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with tab_policy:
        st.dataframe(
            pd.DataFrame(
                [update.model_dump(mode="json") for update in engine.memory.policy_updates]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with tab_compare:
        if st.button("Run budget-matched baselines"):
            engine.run_baselines()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "method": name,
                        "best verified": trace.final_score,
                        "high evaluations": trace.high_fidelity_evaluations,
                        "cost": trace.costs[-1] if trace.costs else 0.0,
                    }
                    for name, trace in engine.baseline_traces.items()
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        original_args = sys.argv[1:]
        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--",
            *original_args,
        ]
        from streamlit.web.cli import main as streamlit_main

        raise SystemExit(streamlit_main())
    main()
