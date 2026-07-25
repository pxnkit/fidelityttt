from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np

from fidelityttt.domains.base import FidelityDomain
from fidelityttt.schemas import ExperimentResult, FidelityLevel, Hypothesis, make_id


@dataclass(frozen=True)
class _ExpressionCandidate:
    expression: str
    complexity: float


_CANDIDATES = [
    _ExpressionCandidate("sin(2*x)", 0.2),
    _ExpressionCandidate("sin(2*x) + 0.3*x*x - 0.2", 0.45),
    _ExpressionCandidate("sin(x) + x*x/3 - 0.2", 0.42),
    _ExpressionCandidate("2*x - x*x*x/2", 0.7),
    _ExpressionCandidate("x*x + cos(2*x)", 0.4),
    _ExpressionCandidate("sin(2*x) + 0.25*x*x", 0.36),
    _ExpressionCandidate("x - x*x*x/6 + x*x/3", 0.66),
    _ExpressionCandidate("cos(x) + 0.4*x*x - 1", 0.43),
]


class _SafeExpression:
    _functions = {
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "log": lambda value: np.log(np.abs(value) + 1e-8),
        "sqrt": lambda value: np.sqrt(np.abs(value)),
    }

    def evaluate(self, expression: str, x: np.ndarray) -> np.ndarray:
        tree = ast.parse(expression, mode="eval")
        return np.asarray(self._visit(tree.body, x), dtype=float)

    def _visit(self, node: ast.AST, x: np.ndarray) -> np.ndarray | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._visit(node.operand, x)
        if isinstance(node, ast.BinOp):
            left = self._visit(node.left, x)
            right = self._visit(node.right, x)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / (right + 1e-8)
            raise ValueError("Operator is not allowed")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in self._functions
            and len(node.args) == 1
        ):
            return self._functions[node.func.id](self._visit(node.args[0], x))
        raise ValueError(f"Unsafe expression node {type(node).__name__}")


class SymbolicRegressionDomain(FidelityDomain):
    name = "symbolic_regression"

    @staticmethod
    def _target(x: np.ndarray) -> np.ndarray:
        return np.sin(2 * x) + 0.3 * x**2 - 0.2

    def _hypothesis(
        self,
        candidate: _ExpressionCandidate,
        *,
        parent_id: str | None = None,
        depth: int = 0,
        step: int = 0,
    ) -> Hypothesis:
        return Hypothesis(
            hypothesis_id=make_id("sym", candidate.expression, parent_id or "root", step),
            domain=self.name,
            representation=candidate.expression,
            parent_id=parent_id,
            features={
                "complexity": candidate.complexity,
                "family": "symbolic_expression",
            },
            lineage_depth=depth,
            created_at_step=step,
        )

    def initial_hypotheses(self) -> list[Hypothesis]:
        return [self._hypothesis(candidate, step=i) for i, candidate in enumerate(_CANDIDATES[:6])]

    def mutate(self, hypothesis: Hypothesis, seed: int) -> Hypothesis:
        rng = np.random.default_rng(seed)
        candidates = [candidate for candidate in _CANDIDATES if candidate.expression != hypothesis.representation]
        candidate = candidates[int(rng.integers(0, len(candidates)))]
        return self._hypothesis(
            candidate,
            parent_id=hypothesis.hypothesis_id,
            depth=hypothesis.lineage_depth + 1,
            step=hypothesis.created_at_step + 1,
        )

    def random_hypothesis(self, seed: int) -> Hypothesis:
        candidate = _CANDIDATES[seed % len(_CANDIDATES)]
        return self._hypothesis(candidate, step=seed)

    def fidelity_levels(self) -> list[FidelityLevel]:
        return [
            FidelityLevel(
                fidelity_id="low_subset",
                name="Low subset",
                domain=self.name,
                cost=1.0,
                expected_latency=0.04,
                noise_level=0.04,
                known_bias_description="Central subset that can reward narrow local fits",
                is_confirmatory=False,
                runner_name="symbolic_subset",
            ),
            FidelityLevel(
                fidelity_id="medium_subset",
                name="Medium subset",
                domain=self.name,
                cost=4.0,
                expected_latency=0.15,
                noise_level=0.015,
                known_bias_description="Broader fit with moderate observation noise",
                is_confirmatory=False,
                runner_name="symbolic_medium",
            ),
            FidelityLevel(
                fidelity_id="high_full",
                name="High full",
                domain=self.name,
                cost=12.0,
                expected_latency=0.55,
                noise_level=0.0,
                known_bias_description="Full held-out interval with strict validity checks",
                is_confirmatory=True,
                runner_name="symbolic_full",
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
        rng = np.random.default_rng(seed + 7919 * replicate_index)
        if fidelity_id == "low_subset":
            x = np.linspace(-0.72, 0.72, 16)
        elif fidelity_id == "medium_subset":
            x = np.linspace(-1.65, 1.65, 128)
        else:
            x = np.linspace(-2.7, 2.7, 512)
        y = self._target(x)
        if level.noise_level:
            y = y + rng.normal(0.0, level.noise_level, size=x.shape)
        error_message = None
        passed = True
        try:
            prediction = _SafeExpression().evaluate(hypothesis.representation, x)
            if prediction.shape == ():
                prediction = np.full_like(x, float(prediction))
            if prediction.shape != x.shape or not np.all(np.isfinite(prediction)):
                raise ValueError("Expression produced invalid values")
            mse = float(np.mean((prediction - y) ** 2))
            score = float(1.0 / (1.0 + mse))
        except (ValueError, SyntaxError, OverflowError, FloatingPointError) as error:
            passed = False
            mse = float("inf")
            score = 0.0
            error_message = str(error)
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
            raw_metrics={"mse": mse, "points": len(x), "interval_max": float(np.max(np.abs(x)))},
            passed_validity=passed,
            runtime_seconds=level.expected_latency,
            cost=level.cost,
            seed=seed,
            replicate_index=replicate_index,
            error_message=error_message,
            created_at_step=step,
        )

    def oracle_best_score(self) -> float:
        return 1.0

