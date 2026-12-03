# Experiment preregistration — 2026-11-16

This file records the evaluation contract, not an outcome-based selection.

- Ten new consecutive seeds: 19030000–19030009.
- Four arms per seed, each 600 physical steps: RL, H3, always request LLM with valid-old-plan waiting, frozen PPO gate + original frozen verifier.
- Main endpoint: burned cells at step 600. Secondary: mean exploration, mean coverage, their 50/50 fusion, requests, accepted/rejected plans.
- Strict success: ours burns fewer cells than each of the other three arms; ties do not count. All ten seeds remain in the main table regardless of success.
- No training, threshold tuning, alternate checkpoint selection, discarded unfavorable seed, or intentionally weakened baseline.
- The same assistant supplies full UAV/personnel plans to both LLM arms from immutable public request snapshots. Actual delay is not visible until arrival.
- The evaluator only displays the earliest unresolved public request per scene, without arm/seed/terminal-outcome labels. Behavior can still reveal the arm, so this is not independent blinding.
- Keep all raw step traces, requests, responses, model hashes, and all attempted seeds. Existing historical runs are not pooled into this new primary analysis.

The exact contract and frozen model/runtime hashes were written to `config.json` before constructing the first evaluation environment. This prose file summarizes that already frozen contract. `planner_protocol.txt` defines visible fields and command semantics.

Existing old-plan semantics are retained: valid assignments continue; first waiting interval and completed/invalid assignments use RL. Personnel missions persist. A returned plan runs for 20 steps, then another request is made when communication is available. The proposed method waits with RL and applies its original whole-plan verifier. All groups share the same synthetic variable-latency process and frozen environment.

Known limits: ten seeds, one frozen training initialization; common initial random state is not an action-independent exogenous event tape; legacy low-level actor privileged features remain unchanged; the gate acts at cycle boundaries rather than every physical step.
