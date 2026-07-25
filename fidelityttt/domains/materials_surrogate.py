from __future__ import annotations

import math

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


class MaterialsSurrogateDomain(FidelityDomain):
    name = "materials_surrogate"

    def _hypothesis(
        self,
        d1: float,
        d2: float,
        *,
        parent_id: str | None = None,
        depth: int = 0,
        step: int = 0,
    ) -> Hypothesis:
        d1 = float(np.clip(d1, -3.0, 3.0))
        d2 = float(np.clip(d2, -3.0, 3.0))
        return Hypothesis(
            hypothesis_id=make_id("mat", f"{d1:.4f}", f"{d2:.4f}", parent_id or "root"),
            domain=self.name,
            representation=f"descriptor({d1:.3f}, {d2:.3f})",
            parent_id=parent_id,
            features={"d1": d1, "d2": d2, "family": "descriptor_vector"},
            lineage_depth=depth,
            created_at_step=step,
        )

    @staticmethod
    def _reference(d1: float, d2: float) -> float:
        target = math.exp(-(((d1 - 0.75) / 0.95) ** 2 + ((d2 - 1.15) / 0.8) ** 2))
        secondary = 0.42 * math.exp(-(((d1 + 1.25) / 1.2) ** 2 + ((d2 + 0.1) / 1.05) ** 2))
        return float(np.clip(0.08 + 0.84 * target + secondary, 0.0, 1.0))

    def initial_hypotheses(self) -> list[Hypothesis]:
        values = [(-2.0, -1.7), (-1.1, 0.0), (0.0, 0.8), (0.7, 1.2), (1.8, -1.8), (2.2, -2.1)]
        return [self._hypothesis(*value, step=i) for i, value in enumerate(values)]

    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(
            float(hypothesis.features["d1"]) + float(rng.normal(0, 0.35)),
            float(hypothesis.features["d2"]) + float(rng.normal(0, 0.35)),
            parent_id=hypothesis.hypothesis_id,
            depth=hypothesis.lineage_depth + 1,
            step=hypothesis.created_at_step + 1,
        )

    def random_hypothesis(self, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)), step=seed)

    def fidelity_levels(self) -> list[FidelityLevel]:
        return [
            FidelityLevel(
                fidelity_id="cheap_surrogate",
                name="Cheap surrogate",
                domain=self.name,
                cost=1.0,
                expected_latency=0.025,
                noise_level=0.045,
                known_bias_description="Linearized surrogate with an out-of-distribution artifact",
                is_confirmatory=False,
                runner_name="materials_cheap",
            ),
            FidelityLevel(
                fidelity_id="strong_surrogate",
                name="Strong surrogate",
                domain=self.name,
                cost=4.0,
                expected_latency=0.13,
                noise_level=0.018,
                known_bias_description="Nonlinear surrogate with reduced artifact strength",
                is_confirmatory=False,
                runner_name="materials_strong",
            ),
            FidelityLevel(
                fidelity_id="reference_model",
                name="Reference model",
                domain=self.name,
                cost=12.0,
                expected_latency=0.62,
                noise_level=0.006,
                known_bias_description="Reference calculation used for confirmation",
                is_confirmatory=True,
                runner_name="materials_reference",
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
        d1 = float(hypothesis.features["d1"])
        d2 = float(hypothesis.features["d2"])
        reference = self._reference(d1, d2)
        artifact = math.exp(-(((d1 - 2.1) / 0.55) ** 2 + ((d2 + 2.0) / 0.55) ** 2))
        if fidelity_id == "cheap_surrogate":
            noiseless = reference + 0.88 * artifact - 0.12 * max(0.0, d2)
        elif fidelity_id == "strong_surrogate":
            noiseless = reference + 0.22 * artifact - 0.03 * max(0.0, d2)
        else:
            noiseless = reference
        rng = np.random.default_rng(seed + 1237 * replicate_index)
        score = float(np.clip(noiseless + rng.normal(0, level.noise_level), 0.0, 1.0))
        return ExperimentResult(
            result_id=make_id("res", hypothesis.hypothesis_id, fidelity_id, seed, replicate_index),
            hypothesis_id=hypothesis.hypothesis_id,
            fidelity_id=fidelity_id,
            score=score,
            raw_metrics={"descriptor": [d1, d2], "artifact_strength": artifact},
            passed_validity=True,
            runtime_seconds=level.expected_latency,
            cost=level.cost,
            seed=seed,
            replicate_index=replicate_index,
            created_at_step=step,
        )

    def oracle_best_score(self) -> float:
        return 0.96

