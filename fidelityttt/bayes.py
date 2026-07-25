from __future__ import annotations

import math


def expected_improvement(mean: float, uncertainty: float, incumbent: float) -> float:
    """Normal expected improvement without requiring SciPy."""
    if uncertainty <= 1e-12:
        return max(0.0, mean - incumbent)
    z = (mean - incumbent) / uncertainty
    normal_pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return max(0.0, (mean - incumbent) * normal_cdf + uncertainty * normal_pdf)


def information_gain(uncertainty: float, reliability: float) -> float:
    prior_variance = max(1e-8, uncertainty**2)
    posterior_variance = prior_variance * max(0.05, 1.0 - reliability)
    return 0.5 * math.log(prior_variance / posterior_variance)

