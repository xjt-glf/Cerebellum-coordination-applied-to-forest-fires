# Fixed-delay seven-arm pilot

This package is the reviewable source copy for the 2026-11-05 pilot. The verified runtime is frozen at `output/async_gate_pilot_20261105/project` from the repository root; run commands there. Do not run this copy against an arbitrary environment revision and merge its results with this pilot.

See [full report](../../../output/async_gate_pilot_20261105/README.md), [3×3 figure](../../../output/async_gate_pilot_20261105/analysis/seven_arm_3x3.png), and [source manifest](preregistered_config.json).

`runtime_patches/` records the environment and allocator adapter changes from the archived prior experiment runtime. These are provenance diffs, not automatically applied production patches. They cover dead-UAV communication, causal personnel telemetry and deterministic personnel ordering.

`runner.py` accepts explicit archived/manual Codex decisions. `analyze.py` audits all runs and creates line figures. `replay.py` verifies every public frame, evaluation step, cycle and personnel event from archived answers. `diagnose_execution.py` records a post-run boundary-goal reproducer without changing frozen trajectories. No neural model was trained by this package.
