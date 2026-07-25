from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fidelityttt.baselines import BaselineTrace, run_baselines
from fidelityttt.confirmation import ConfirmationScheduler
from fidelityttt.controller import BayesianController
from fidelityttt.experiment_runner import ExperimentRunner
from fidelityttt.fidelity_bench import FidelityBench
from fidelityttt.memory import DiscoveryMemory
from fidelityttt.metrics import compute_metrics, reward_weight_distribution
from fidelityttt.policy_update import ConfidenceWeightedUpdateGate
from fidelityttt.proposal import ProposalPolicy
from fidelityttt.proxy_bias import ProxyBiasModel
from fidelityttt.reports import write_dashboard_snapshot
from fidelityttt.schemas import BudgetState, ControllerDecision, RunMetrics, make_id
from fidelityttt.storage import RunStore


class DiscoveryEngine:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        run_dir: str | Path,
    ):
        self.config = config
        self.seed = int(config.get("seed", 7))
        self.steps = int(config.get("steps", 80))
        self.domain = FidelityBench.create(str(config.get("domain", "synthetic")))
        self.levels = self.domain.fidelity_levels()
        budget_config = config.get("budget", {})
        self.budget = BudgetState(
            total=float(budget_config.get("total_cost", 200.0)),
            high_fidelity_limit=int(budget_config.get("high_fidelity_evals", 15)),
        )
        self.run_dir = Path(run_dir)
        self.store = RunStore(self.run_dir)
        self.store.write_config(config)
        for level in self.levels:
            self.store.append("fidelity_level", level)
        self.memory = DiscoveryMemory(self.levels, self.store)
        for hypothesis in self.domain.initial_hypotheses():
            self.memory.add_hypothesis(hypothesis)
        controller_config = config.get("controller", {})
        self.controller = BayesianController(
            lambda_cost=float(controller_config.get("lambda_cost", 0.4)),
            lambda_risk=float(controller_config.get("lambda_risk", 1.0)),
            lambda_time=float(controller_config.get("lambda_time", 0.05)),
        )
        self.bias_model = ProxyBiasModel(seed=self.seed)
        self.proposal = ProposalPolicy(self.domain)
        self.runner = ExperimentRunner(self.domain)
        self.update_gate = ConfidenceWeightedUpdateGate()
        self.confirmation_scheduler = ConfirmationScheduler()
        self.baseline_traces: dict[str, BaselineTrace] = {}
        self.metrics = RunMetrics()
        self.current_step = 0
        self.started_at = time.perf_counter()
        self.stopped = False

    def _mutate_decision(self, step: int) -> ControllerDecision:
        candidates = list(self.memory.hypotheses.values())
        parent = max(
            candidates,
            key=lambda hypothesis: (
                hypothesis.posterior_mean_high
                or hypothesis.best_high_score
                or hypothesis.best_medium_score
                or hypothesis.best_low_score
                or 0.0
            )
            + 0.1 * (hypothesis.posterior_uncertainty or 0.2),
        )
        child = self.proposal.mutate(parent, self.memory, self.seed + step * 65537)
        child.created_at_step = step
        self.memory.add_hypothesis(child)
        decision = ControllerDecision(
            decision_id=make_id("dec", step, "mutate", parent.hypothesis_id, child.hypothesis_id),
            step=step,
            action_type="mutate",
            hypothesis_id=child.hypothesis_id,
            score_total=0.0,
            score_terms={"lineage_depth": float(child.lineage_depth)},
            budget_remaining=self.budget.remaining,
            explanation=(
                f"Mutated {parent.hypothesis_id} to explore a nearby candidate while "
                "preserving lineage and the current proposal policy version"
            ),
        )
        self.memory.add_decision(decision)
        return decision

    def step_once(self) -> ControllerDecision:
        if self.stopped:
            return ControllerDecision(
                decision_id=make_id("dec", self.current_step, "stopped"),
                step=self.current_step,
                action_type="stop",
                budget_remaining=self.budget.remaining,
                explanation="Run is already stopped",
            )
        step = self.current_step
        proposal_interval = int(self.config.get("proposal_interval", 7))
        max_hypotheses = int(self.config.get("max_hypotheses", 36))
        if (
            step > 0
            and step % proposal_interval == 0
            and len(self.memory.hypotheses) < max_hypotheses
        ):
            decision = self._mutate_decision(step)
            self.current_step += 1
            return decision
        decision = self.controller.choose(
            step=step,
            memory=self.memory,
            bias_model=self.bias_model,
            budget=self.budget,
        )
        self.memory.add_decision(decision)
        if decision.action_type == "stop":
            self.stopped = True
            return decision
        hypothesis = self.memory.hypotheses[decision.hypothesis_id or ""]
        fidelity = self.memory.levels[decision.fidelity_id or ""]
        replicate_index = self.memory.replicate_count(
            hypothesis.hypothesis_id,
            fidelity.fidelity_id,
        )
        self.budget.charge(fidelity)
        result = self.runner.run_experiment(
            hypothesis,
            fidelity,
            self.seed + step * 1009,
            replicate_index=replicate_index,
            step=step,
        )
        self.memory.add_result(result)
        self.bias_model.fit(self.memory)
        self.store.append(
            "proxy_bias_snapshot",
            {
                "snapshot_id": make_id("bias", step, len(self.memory.results)),
                "step": step,
                **self.bias_model.snapshot(),
            },
        )
        update_interval = int(self.config.get("policy_update_interval", 5))
        if len(self.memory.results) >= 3 and step % update_interval == 0:
            recent = self.memory.results[-min(5, len(self.memory.results)) :]
            update = self.update_gate.build_update(
                step=step,
                results=recent,
                memory=self.memory,
                bias_model=self.bias_model,
                policy_version=self.proposal.version,
            )
            self.memory.add_policy_update(update)
            self.proposal.update(update, self.memory)
        self.current_step += 1
        return decision

    def run(self, steps: int | None = None) -> RunMetrics:
        target = self.steps if steps is None else min(self.steps, self.current_step + steps)
        while self.current_step < target and not self.stopped:
            self.step_once()
        self.finalize()
        return self.metrics

    def run_baselines(self) -> dict[str, BaselineTrace]:
        names = list(
            self.config.get(
                "baselines",
                [
                    "MultiFidelityBO",
                    "Hyperband",
                    "CheapProxyGreedy",
                    "SingleFidelityTTTLow",
                    "SingleFidelityTTTHigh",
                    "EqualBudgetHighFidelity",
                ],
            )
        )
        self.baseline_traces = run_baselines(
            self.domain,
            names,
            budget=self.budget.total,
            high_fidelity_limit=self.budget.high_fidelity_limit,
            seed=self.seed,
        )
        return self.baseline_traces

    def finalize(self) -> RunMetrics:
        if not self.baseline_traces and self.config.get("run_baselines", True):
            self.run_baselines()
        self.metrics = compute_metrics(
            self.memory,
            self.budget,
            self.bias_model,
            self.domain.oracle_best_score(),
            time.perf_counter() - self.started_at,
        )
        metrics_payload = self.metrics.model_dump(mode="json")
        metrics_payload["reward_weight_distribution"] = reward_weight_distribution(self.memory)
        metrics_payload["confirmation_queue"] = [
            decision.model_dump(mode="json")
            for decision in self.confirmation_scheduler.select_confirmation_candidates(
                self.memory,
                self.budget,
            )
        ]
        metrics_payload["baselines"] = {
            name: {
                "final_score": trace.final_score,
                "high_fidelity_evaluations": trace.high_fidelity_evaluations,
                "costs": trace.costs,
                "best_verified": trace.best_verified,
            }
            for name, trace in self.baseline_traces.items()
        }
        self.store.write_json("metrics.json", metrics_payload)
        write_dashboard_snapshot(
            self.run_dir,
            self.memory,
            self.metrics,
            self.baseline_traces,
        )
        return self.metrics

    def export_state(self) -> dict[str, Any]:
        return {
            "step": self.current_step,
            "budget": self.budget.model_dump(mode="json"),
            "metrics": self.metrics.model_dump(mode="json"),
            "memory": self.memory.snapshot(),
            "recent_decisions": [
                decision.model_dump(mode="json")
                for decision in self.memory.decisions[-10:]
            ],
            "hypotheses": [
                hypothesis.model_dump(mode="json")
                for hypothesis in self.memory.hypotheses.values()
            ],
        }

    def close(self) -> None:
        self.store.close()

