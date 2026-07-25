# Paper roadmap

## Phase 1

Stabilize the benchmark API, replay format, and controller invariants.

Exit criteria:

- Deterministic tests pass
- Reference labels cannot leak
- Every decision has a cost and explanation
- Every reported discovery has reference evidence

## Phase 2

Run the registered synthetic study.

Exit criteria:

- Twenty seeds
- Held-out bias families
- Full ablation matrix
- Bootstrap confidence intervals
- Independent artifact replay

## Phase 3

Add two executable real tasks.

Recommended targets:

- Symbolic regression with fixed held-out datasets
- CPU numerical kernels with correctness and timing isolation

Exit criteria:

- Stable evaluators
- Repeated timing
- Hidden test split
- Budget-matched baselines

## Phase 4

Add a learned proposal policy.

Requirements:

- Frozen base checkpoint
- Versioned reward-weighted examples
- Held-out update validation
- Rollback on harm
- Fixed compute accounting
- CPU heuristic remains available

## Phase 5

Prepare an archival artifact.

Deliverables:

- Locked environment
- Dataset checksums
- Full run manifest
- Tables regenerated from logs
- Failure appendix
- Reviewer quickstart
- Model and compute disclosure

