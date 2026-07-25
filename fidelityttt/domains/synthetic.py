from __future__ import annotations

import math

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


class SyntheticDomain(FidelityDomain):
    name = "synthetic"

    @staticmethod
    def high_function(x: float) -> float:
        broad = 0.23 * math.exp(-((x + 0.35) / 1.45) ** 2)
        discovery = 0.79 * math.exp(-((x - 1.35) / 0.62) ** 2)
        decoy_crater = 0.18 * math.exp(-((x + 2.15) / 0.52) ** 2)
        ripple = 0.035 * math.cos(3.1 * x)
        return float(np.clip(0.12 + broad + discovery - decoy_crater + ripple, 0.0, 1.0))

    @staticmethod
    def low_bias(x: float) -> float:
        proxy_trap = 0.92 * math.exp(-((x + 2.15) / 0.48) ** 2)
        hidden_penalty = 0.16 * math.exp(-((x - 1.35) / 0.78) ** 2)
        return proxy_trap - hidden_penalty

    @staticmethod
    def medium_bias(x: float) -> float:
        proxy_trap = 0.24 * math.exp(-((x + 2.15) / 0.65) ** 2)
        hidden_penalty = 0.05 * math.exp(-((x - 1.35) / 0.9) ** 2)
        return proxy_trap - hidden_penalty

    def _hypothesis(
        self,
        x: float,
        *,
        parent_id: str | None = None,
        depth: int = 0,
        step: int = 0,
    ) -> Hypothesis:
        x = float(np.clip(x, -4.0, 4.0))
        return Hypothesis(
            hypothesis_id=make_id("syn", f"{x:.6f}", parent_id or "root", step),
            domain=self.name,
            representation=f"x = {x:.4f}",
            parent_id=parent_id,
            features={"x": x, "family": "point"},
            lineage_depth=depth,
            created_at_step=step,
        )

    def initial_hypotheses(self) -> list[Hypothesis]:
        return [
            self._hypothesis(x, step=index)
            for index, x in enumerate([-3.2, -2.15, -1.0, 0.25, 1.15, 1.75, 2.8])
        ]

    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        scale = max(0.09, 0.62 / (1 + hypothesis.lineage_depth * 0.22))
        phase = (seed // 65537) % 4
        direction = 1.0 if phase in (0, 1) else -1.0
        magnitude = scale * float(0.22 + 0.20 * rng.random())
        x = float(hypothesis.features["x"]) + direction * magnitude
        return self._hypothesis(
            x,
            parent_id=hypothesis.hypothesis_id,
            depth=hypothesis.lineage_depth + 1,
            step=hypothesis.created_at_step + 1,
        )

    def random_hypothesis(self, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(float(rng.uniform(-4.0, 4.0)), step=seed)

    def fidelity_levels(self) -> list[FidelityLevel]:
        return [
            FidelityLevel(
                fidelity_id="low_proxy",
                name="Low proxy",
                domain=self.name,
                cost=1.0,
                expected_latency=0.03,
                noise_level=0.055,
                known_bias_description="Fast proxy with a deliberate attractive decoy region",
                is_confirmatory=False,
                runner_name="synthetic_low",
            ),
            FidelityLevel(
                fidelity_id="medium_sim",
                name="Medium simulation",
                domain=self.name,
                cost=4.0,
                expected_latency=0.12,
                noise_level=0.022,
                known_bias_description="Partial correction of the low-fidelity decoy",
                is_confirmatory=False,
                runner_name="synthetic_medium",
            ),
            FidelityLevel(
                fidelity_id="high_reference",
                name="High reference",
                domain=self.name,
                cost=12.0,
                expected_latency=0.5,
                noise_level=0.008,
                known_bias_description="Reference evaluator used for verified discoveries",
                is_confirmatory=True,
                runner_name="synthetic_high",
            ),
        ]

    def evaluate(
        self,
        hypothesis: Hypothesis,
        fidelity_id: str,
        seed: int,
        replicate_index: int = 0,
        step: int = 0,
    ) -> ExperimentResult:
        levels = {level.fidelity_id: level for level in self.fidelity_levels()}
        if fidelity_id not in levels:
            raise KeyError(f"Unknown fidelity {fidelity_id}")
        level = levels[fidelity_id]
        x = float(hypothesis.features["x"])
        rng = np.random.default_rng(seed + 1009 * replicate_index)
        high = self.high_function(x)
        if fidelity_id == "low_proxy":
            noiseless = high + self.low_bias(x)
        elif fidelity_id == "medium_sim":
            noiseless = high + self.medium_bias(x)
        else:
            noiseless = high
        noise = float(rng.normal(0.0, level.noise_level))
        score = float(np.clip(noiseless + noise, 0.0, 1.0))
        return ExperimentResult(
            result_id=make_id(
                "res",
                hypothesis.hypothesis_id,
                fidelity_id,
                seed,
                replicate_index,
            ),
            hypothesis_id=hypothesis.hypothesis_id,
            fidelity_id=fidelity_id,
            score=score,
            raw_metrics={
                "x": x,
                "noiseless_score": float(np.clip(noiseless, 0.0, 1.0)),
                "noise": noise,
            },
            passed_validity=True,
            runtime_seconds=level.expected_latency,
            cost=level.cost,
            seed=seed,
            replicate_index=replicate_index,
            created_at_step=step,
        )

    def oracle_best_score(self) -> float:
        xs = np.linspace(-4.0, 4.0, 5000)
        return float(max(self.high_function(float(x)) for x in xs))
