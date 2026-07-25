from __future__ import annotations

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


class NumericalKernelDomain(FidelityDomain):
    name = "numerical_kernel"

    def _hypothesis(
        self,
        tile: int,
        vectorize: float,
        fast_math: float,
        *,
        parent_id: str | None = None,
        depth: int = 0,
        step: int = 0,
    ) -> Hypothesis:
        tile = int(np.clip(tile, 4, 128))
        vectorize = float(np.clip(vectorize, 0.0, 1.0))
        fast_math = float(np.clip(fast_math, 0.0, 1.0))
        return Hypothesis(
            hypothesis_id=make_id("ker", tile, f"{vectorize:.3f}", f"{fast_math:.3f}", parent_id or "root"),
            domain=self.name,
            representation=f"tile={tile}, vectorize={vectorize:.2f}, fast_math={fast_math:.2f}",
            parent_id=parent_id,
            features={
                "tile": tile,
                "vectorize": vectorize,
                "fast_math": fast_math,
                "family": "blocked_kernel",
            },
            lineage_depth=depth,
            created_at_step=step,
        )

    def initial_hypotheses(self) -> list[Hypothesis]:
        values = [(8, 0.2, 0.0), (16, 0.6, 0.1), (32, 0.8, 0.3), (64, 0.9, 0.75), (96, 1.0, 0.95)]
        return [self._hypothesis(*value, step=i) for i, value in enumerate(values)]

    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(
            int(hypothesis.features["tile"]) + int(rng.choice([-16, -8, 8, 16])),
            float(hypothesis.features["vectorize"]) + float(rng.normal(0, 0.12)),
            float(hypothesis.features["fast_math"]) + float(rng.normal(0, 0.14)),
            parent_id=hypothesis.hypothesis_id,
            depth=hypothesis.lineage_depth + 1,
            step=hypothesis.created_at_step + 1,
        )

    def random_hypothesis(self, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        return self._hypothesis(int(rng.integers(1, 16)) * 8, float(rng.random()), float(rng.random()), step=seed)

    def fidelity_levels(self) -> list[FidelityLevel]:
        return [
            FidelityLevel(
                fidelity_id="static_estimate",
                name="Static estimate",
                domain=self.name,
                cost=1.0,
                expected_latency=0.02,
                noise_level=0.02,
                known_bias_description="Rewards optimistic tiling and fast math",
                is_confirmatory=False,
                runner_name="kernel_static",
            ),
            FidelityLevel(
                fidelity_id="short_benchmark",
                name="Short benchmark",
                domain=self.name,
                cost=4.0,
                expected_latency=0.18,
                noise_level=0.025,
                known_bias_description="Few friendly shapes with limited correctness coverage",
                is_confirmatory=False,
                runner_name="kernel_short",
            ),
            FidelityLevel(
                fidelity_id="full_benchmark",
                name="Full benchmark",
                domain=self.name,
                cost=12.0,
                expected_latency=0.7,
                noise_level=0.012,
                known_bias_description="Full correctness and repeated timing suite",
                is_confirmatory=True,
                runner_name="kernel_full",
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
        tile = float(hypothesis.features["tile"])
        vectorize = float(hypothesis.features["vectorize"])
        fast_math = float(hypothesis.features["fast_math"])
        rng = np.random.default_rng(seed + 4099 * replicate_index)
        throughput = 0.28 + 0.35 * vectorize + 0.28 * np.exp(-((tile - 48) / 34) ** 2)
        if fidelity_id == "static_estimate":
            base = throughput + 0.38 * fast_math + 0.12 * (tile / 128)
            correctness = 1.0
            shapes = 0
        elif fidelity_id == "short_benchmark":
            base = throughput + 0.18 * fast_math
            correctness = 1.0 - 0.18 * max(0.0, fast_math - 0.72)
            shapes = 4
        else:
            correctness = 1.0 - 0.78 * max(0.0, fast_math - 0.62) - 0.22 * max(0.0, tile / 128 - 0.58)
            base = throughput * max(0.0, correctness)
            shapes = 24
        score = float(np.clip(base + rng.normal(0, level.noise_level), 0.0, 1.0))
        passed = bool(correctness >= 0.82)
        if not passed:
            score *= 0.25
        return ExperimentResult(
            result_id=make_id("res", hypothesis.hypothesis_id, fidelity_id, seed, replicate_index),
            hypothesis_id=hypothesis.hypothesis_id,
            fidelity_id=fidelity_id,
            score=score,
            raw_metrics={"correctness": float(correctness), "shapes": shapes, "estimated_speedup": 1.0 + 2.2 * score},
            passed_validity=passed,
            runtime_seconds=level.expected_latency,
            cost=level.cost,
            seed=seed,
            replicate_index=replicate_index,
            created_at_step=step,
        )

    def oracle_best_score(self) -> float:
        return 0.93

