# Experimental protocol

This document defines the evidence needed before FidelityTTT can support a research claim.

## Main questions

1. Does cost-aware fidelity selection improve verified reward per unit cost
2. Does confidence-weighted updating reduce proxy exploitation
3. Does confirmation scheduling reduce false discoveries
4. Does proxy calibration transfer to held-out bias families
5. Does the method outperform strong alternatives at the same reference budget

## Primary comparison

Use the same candidate generator, total cost, reference-evaluation limit, and seed set for every method.

Report:

- Mean best verified reward
- Median best verified reward
- Bootstrap 95 percent confidence interval
- Simple regret
- Reference evaluations used
- Total cost
- Wall-clock time
- Proxy exploitation rate
- Calibration error
- Reproducibility pass rate

The primary test compares FidelityTTT with multi-fidelity Bayesian optimization and high-fidelity test-time search.

## Seed protocol

The paper configuration defines ten fixed seeds. Add ten fresh held-out seeds before final reporting. Do not select seeds after viewing results.

For each seed:

1. Freeze the hidden reference objective
2. Freeze the proxy-bias family
3. Run every method with the same budget
4. Save the complete run directory
5. Recompute metrics from logs
6. Verify the reference count independently

## Required ablations

- No proxy-bias model
- No confidence-weighted update
- Low-fidelity updates only
- High-fidelity updates only
- No confirmation scheduler
- No replication
- No policy updates
- No multi-fidelity controller
- Hyperband only
- Oracle proxy bias
- Oracle fidelity controller

## Held-out bias study

Train or calibrate on one family of proxy distortions and evaluate on:

- Shifted decoy locations
- Stronger proxy optimism
- Underestimated medium-fidelity bias
- Heteroscedastic noise
- Discontinuous validity regions
- Correlated replicate noise

The controller must not read the family label.

## Statistical reporting

- Use paired seed-level differences
- Report confidence intervals and effect sizes
- Include all registered seeds
- Keep failures in the denominator
- Separate exploratory results from confirmatory results
- Never use proxy reward as the headline metric

## Acceptance gate

Continue to a full paper study only if FidelityTTT improves best verified reward against both required baselines without exceeding their reference-evaluation count.

The checked seed is a software acceptance test. It does not replace this protocol.

