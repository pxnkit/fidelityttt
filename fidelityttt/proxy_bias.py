from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fidelityttt.memory import DiscoveryMemory
from fidelityttt.schemas import ExperimentResult, Hypothesis


@dataclass
class BiasPrediction:
    mean: float
    uncertainty: float
    risk: float


class ProxyBiasModel:
    """Small bootstrap ridge ensemble that maps proxy evidence to reference reward."""

    def __init__(self, bootstrap_models: int = 16, seed: int = 0):
        self.bootstrap_models = bootstrap_models
        self.seed = seed
        self.coefficients: list[np.ndarray] = []
        self.residual_scale = 0.22
        self.training_pairs = 0

    @staticmethod
    def _numeric_feature(hypothesis: Hypothesis) -> float:
        values = [
            float(value)
            for value in hypothesis.features.values()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if not values:
            return 0.0
        clipped = [float(np.tanh(value / 3.0)) for value in values[:4]]
        return float(np.mean(clipped))

    def _features(
        self,
        hypothesis: Hypothesis,
        low: float | None,
        medium: float | None,
    ) -> np.ndarray:
        low_value = 0.5 if low is None else low
        medium_value = low_value if medium is None else medium
        return np.asarray(
            [
                1.0,
                low_value,
                medium_value,
                low_value - medium_value,
                self._numeric_feature(hypothesis),
                float(low is not None),
                float(medium is not None),
            ],
            dtype=float,
        )

    def fit(self, memory: DiscoveryMemory) -> None:
        pairs = memory.paired_scores()
        self.training_pairs = len(pairs)
        if len(pairs) < 2:
            self.coefficients = []
            return
        matrix = np.vstack(
            [self._features(hypothesis, low, medium) for hypothesis, low, medium, _ in pairs]
        )
        targets = np.asarray([high for _, _, _, high in pairs], dtype=float)
        rng = np.random.default_rng(self.seed + len(pairs))
        coefficients = []
        for _ in range(self.bootstrap_models):
            indices = rng.integers(0, len(pairs), size=len(pairs))
            sample_x = matrix[indices]
            sample_y = targets[indices]
            ridge = np.eye(sample_x.shape[1]) * 0.06
            ridge[0, 0] = 0.001
            try:
                beta = np.linalg.solve(sample_x.T @ sample_x + ridge, sample_x.T @ sample_y)
            except np.linalg.LinAlgError:
                beta = np.linalg.pinv(sample_x) @ sample_y
            coefficients.append(beta)
        self.coefficients = coefficients
        ensemble_mean = np.mean(matrix @ np.vstack(coefficients).T, axis=1)
        self.residual_scale = float(
            max(0.035, np.sqrt(np.mean((targets - ensemble_mean) ** 2)))
        )

    def predict_high(
        self,
        hypothesis: Hypothesis,
        observed_results: list[ExperimentResult],
        *,
        low_id: str,
        medium_id: str,
    ) -> tuple[float, float]:
        def average(fidelity_id: str) -> float | None:
            scores = [
                result.score
                for result in observed_results
                if result.fidelity_id == fidelity_id and result.passed_validity
            ]
            return float(np.mean(scores)) if scores else None

        low = average(low_id)
        medium = average(medium_id)
        if not self.coefficients:
            if medium is not None:
                mean = 0.15 + 0.72 * medium + 0.08 * (low if low is not None else medium)
                uncertainty = 0.16
            elif low is not None:
                mean = 0.18 + 0.58 * low
                uncertainty = 0.26
            else:
                mean = 0.5
                uncertainty = 0.34
            return float(np.clip(mean, 0, 1)), uncertainty
        features = self._features(hypothesis, low, medium)
        predictions = np.asarray([features @ beta for beta in self.coefficients])
        mean = float(np.clip(np.mean(predictions), 0.0, 1.0))
        uncertainty = float(
            np.clip(np.std(predictions) + self.residual_scale, 0.025, 0.5)
        )
        return mean, uncertainty

    def proxy_exploitation_risk(
        self,
        hypothesis: Hypothesis,
        observed_results: list[ExperimentResult],
        *,
        low_id: str,
        medium_id: str,
    ) -> float:
        by_fidelity: dict[str, list[float]] = {}
        for result in observed_results:
            if result.passed_validity:
                by_fidelity.setdefault(result.fidelity_id, []).append(result.score)
        low = np.mean(by_fidelity.get(low_id, [])) if by_fidelity.get(low_id) else None
        medium = (
            np.mean(by_fidelity.get(medium_id, []))
            if by_fidelity.get(medium_id)
            else None
        )
        mean, uncertainty = self.predict_high(
            hypothesis,
            observed_results,
            low_id=low_id,
            medium_id=medium_id,
        )
        disagreement = abs(float(low) - float(medium)) if low is not None and medium is not None else 0.0
        optimistic_gap = max(0.0, float(low) - mean) if low is not None else 0.0
        low_only_penalty = 0.15 if low is not None and medium is None and low > 0.78 else 0.0
        return float(
            np.clip(
                0.9 * disagreement + 0.95 * optimistic_gap + 0.35 * uncertainty + low_only_penalty,
                0.0,
                1.0,
            )
        )

    def calibration_error(self, memory: DiscoveryMemory) -> float:
        pairs = memory.paired_scores()
        if not pairs:
            return 0.0
        errors = []
        for hypothesis, _, _, high in pairs:
            prediction, _ = self.predict_high(
                hypothesis,
                memory.results_for(hypothesis.hypothesis_id),
                low_id=memory.low_id,
                medium_id=memory.medium_id,
            )
            errors.append(abs(prediction - high))
        return float(np.mean(errors))

    def snapshot(self) -> dict[str, object]:
        return {
            "training_pairs": self.training_pairs,
            "ensemble_size": len(self.coefficients),
            "residual_scale": self.residual_scale,
            "coefficients": [coefficient.tolist() for coefficient in self.coefficients],
        }

