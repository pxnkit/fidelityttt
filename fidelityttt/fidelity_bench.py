from __future__ import annotations

from fidelityttt.domains import (
    AlgorithmDesignDomain,
    MaterialsSurrogateDomain,
    NumericalKernelDomain,
    SymbolicRegressionDomain,
    SyntheticDomain,
)
from fidelityttt.domains.base import FidelityDomain


class FidelityBench:
    """Registry for deterministic multi-fidelity discovery domains."""

    _domains: dict[str, type[FidelityDomain]] = {
        "synthetic": SyntheticDomain,
        "symbolic_regression": SymbolicRegressionDomain,
        "algorithm_design": AlgorithmDesignDomain,
        "numerical_kernel": NumericalKernelDomain,
        "materials_surrogate": MaterialsSurrogateDomain,
    }

    @classmethod
    def names(cls) -> list[str]:
        return sorted(cls._domains)

    @classmethod
    def create(cls, name: str) -> FidelityDomain:
        try:
            return cls._domains[name]()
        except KeyError as error:
            choices = ", ".join(cls.names())
            raise ValueError(f"Unknown domain {name}. Choose one of {choices}") from error


FidelityDomain = FidelityDomain

