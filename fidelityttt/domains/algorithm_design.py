from __future__ import annotations

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


class AlgorithmDesignDomain(FidelityDomain):
    name = "algorithm_design"

    def _hypothesis(
        self,
        greed: float,
        robustness: float,
        *,
        parent_id: str | None = None,
        depth: int = 0,
        step: int = 0,
    ) -> Hypothesis:
        greed = float(np.clip(greed, 0.0, 1.0))
        robustness = float(np.clip(robustness, 0.0, 1.0))
        return Hypothesis(
            hypothesis_id=make_id("alg", f"{greed:.4f}", f"{robustness:.4f}", parent_id or "root"),
            domain=self.name,
            representation=f"priority(greed={greed:.2f}, robustness={robustness:.2f})",
            parent_id=parent_id,
            features={"greed": greed, "robustness": robustness, "family": "priority_rule"},
            lineage_depth=depth,
            created_at_step=step,
        )

    def initial_hypotheses(self) -> list[Hypothesis]:
        settings = [(0.95, 0.1), (0.8, 0.3), (0.65, 0.65), (0.45, 0.85), (0.25, 0.95)]
        return [self._hypothesis(*values, step=i) for i, values in enumerate(settings)]

    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(
            float(hypothesis.features["greed"]) + float(rng.normal(0, 0.12)),
            float(hypothesis.features["robustness"]) + float(rng.normal(0, 0.12)),
            parent_id=hypothesis.hypothesis_id,
            depth=hypothesis.lineage_depth + 1,
            step=hypothesis.created_at_step + 1,
        )

    def random_hypothesis(self, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(float(rng.random()), float(rng.random()), step=seed)

    def fidelity_levels(self) -> list[FidelityLevel]:
        return [
            FidelityLevel(
                fidelity_id="tiny_public",
                name="Tiny public",
                domain=self.name,
                cost=1.0,
                expected_latency=0.03,
                noise_level=0.025,
                known_bias_description="Small instances over-reward aggressive greedy rules",
                is_confirmatory=False,
                runner_name="algorithm_tiny",
            ),
            FidelityLevel(
                fidelity_id="stress_random",
                name="Stress random",
                domain=self.name,
                cost=4.0,
                expected_latency=0.14,
                noise_level=0.012,
                known_bias_description="Randomized medium instances expose brittle shortcuts",
                is_confirmatory=False,
                runner_name="algorithm_stress",
            ),
            FidelityLevel(
                fidelity_id="hidden_full",
                name="Hidden full",
                domain=self.name,
                cost=12.0,
                expected_latency=0.52,
                noise_level=0.005,
                known_bias_description="Adversarial held-out suite",
                is_confirmatory=True,
                runner_name="algorithm_hidden",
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
        level = levels[fidelity_id]
        greed = float(hypothesis.features["greed"])
        robust = float(hypothesis.features["robustness"])
        rng = np.random.default_rng(seed + replicate_index * 2027)
        if fidelity_id == "tiny_public":
            base = 0.28 + 0.66 * greed + 0.08 * robust
            instances = 12
        elif fidelity_id == "stress_random":
            base = 0.38 + 0.37 * greed + 0.34 * robust - 0.25 * max(0.0, greed - 0.78)
            instances = 96
        else:
            balance = 1.0 - abs(greed - 0.58)
            base = 0.18 + 0.43 * balance + 0.38 * robust - 0.32 * max(0.0, greed - 0.76)
            instances = 320
        score = float(np.clip(base + rng.normal(0, level.noise_level), 0.0, 1.0))
        return ExperimentResult(
            result_id=make_id("res", hypothesis.hypothesis_id, fidelity_id, seed, replicate_index),
            hypothesis_id=hypothesis.hypothesis_id,
            fidelity_id=fidelity_id,
            score=score,
            raw_metrics={"instances": instances, "constraint_violations": int(greed > 0.9 and fidelity_id != "tiny_public")},
            passed_validity=True,
            runtime_seconds=level.expected_latency,
            cost=level.cost,
            seed=seed,
            replicate_index=replicate_index,
            created_at_step=step,
        )

    def oracle_best_score(self) -> float:
        return 0.96

