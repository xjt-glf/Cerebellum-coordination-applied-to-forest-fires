# Shared planning-loop repair: two frozen-gate regressions

Both prespecified seeds ran to 600 physical steps in both arms. The same assistant generated full UAV and personnel plans from each request's own immutable public snapshot, including predicted variable latency, without consulting that branch's hidden fire grid or future delay sample. No gate training occurred. Every legal successful returned plan was accepted.

## Results

| Seed | Method | Fire-affected cells | Mean exploration | Mean coverage | Fusion | Requests |
|---|---|---:|---:|---:|---:|---:|
| 19200008 | Always LLM | 389 | 59.31% | 86.88% | 73.10% | 19 |
| 19200008 | Frozen PPO gate | 396 | 56.48% | 84.72% | 70.60% | 17 |
| 19200009 | Always LLM | 513 | 59.49% | 90.80% | 75.14% | 18 |
| 19200009 | Frozen PPO gate | 486 | 59.70% | 94.82% | 77.26% | 19 |

| Seed | Method | Old → repaired fire | Change | Coverage change (pp) |
|---|---|---:|---:|---:|
| 19200008 | Always LLM | 443 → 389 | -54 | -7.43 |
| 19200008 | Frozen PPO gate | 485 → 396 | -89 | -12.53 |
| 19200009 | Always LLM | 531 → 513 | -18 | -6.18 |
| 19200009 | Frozen PPO gate | 532 → 486 | -46 | -0.72 |

The gate's failure gap on 19200008 shrank from +42 to +7 cells; 19200009 changed from +1 to −27. Both arms improved fire area on both seeds, but coverage declined relative to the old experiments, particularly on 19200008. These are two known development failures, with one seeded gate trajectory each. They do not establish an 80% unseen-seed win rate, statistical significance, or a gate-only causal benefit.

Post-hoc regional accounting makes the improvement more concrete. On 19200008, the gate's southern first-extinguishing event moved from step 435 to 167 and southern fire-affected cells fell from 213 to 131. Its remaining +7-cell deficit consists of north +9, south −2 and west 0 relative to the repaired always-LLM arm. On 19200009, its middle first-extinguishing event moved from 316 to 192 and middle affected cells fell from 201 to 167; the repaired gate's −27-cell advantage consists of middle −22, southwest −3 and northeast −2. These are exhaustive geographic accounts, not isolated causal estimates of any one change. The old region definitions and measurements are preserved in `output/three_action_failure_diagnosis_20261118/regional_endpoints.csv`.

## Common changes and unchanged controls

- The same planning protocol in both arms adds 25-tile survey freshness/unknown-area feedback, observed-front personnel allocation, lower-bound arrival estimates, explicit inspection of mission progress, and forecast-delay-aware relay/charge handovers.
- The new personnel controller validates movement/retreat waypoints once at **actual local receipt** using only that person's private map and position. It trims an intermediate detour only if the shortcut is entirely known healthy and saves more than two cells; affected/unknown corridors block trimming. A burned waypoint's existing safe projection is made consistent with the completion target.
- This run recorded **15 route-trim events** and **0 safe-projection events**. The latter path passed its unit check but was not exercised by these four rollouts. The 15 trim events are person-command events, not 15 independent experiments.
- Frozen checkpoint: `output/three_action_gate_20261117/frozen.pt`; policy hash `ecca305dcc6a810a91af9c77b8a000d01cb897aec91339fd729fdbd0e352af38`. Gate features and weights, local actor, allocator, fire physics, private-map communication, variable-delay model, 20-step plan execution, 5-step local action, 40-step timeout, and all-accept verifier were unchanged. This gate still decides at cycle boundaries, not every physical step.
- These improvements are a combined planning/execution package with manually adapted plans. They do not isolate survey, allocation, or waypoint repair effects. The gate receives its original features; the additional survey/allocation fields are for the planner. Request schedules and aircraft positions can yield different delay samples from the same unchanged latency law.
- Changes are isolated in `workspace_snapshot/experiments/joint_control/planning_loop.py`; historical runs and runtime source files were not overwritten. There was one canceled, unanswered setup before planning, preserved in `output/planning_loop_setup_unanswered_20261118` (zero answers and no evaluated episode outcomes).

## Remaining execution issues and next step

Coverage loss still cancels personnel missions and reconnection does not restore them automatically. Some issued plans therefore wait for local receipt, while other formerly active orders must be resent. The frozen low-level relay can also drift beyond the 12-cell communication boundary even with a relay task label, and completed scouts/fully charged aircraft can be reassigned during waiting. These unchanged mechanisms caused continuing command-delivery and coverage losses. Compact staging and verified relay handovers improved late-run coverage but did not remove earlier losses.

The result supports retaining this planning-loop repair as a development candidate. It is **not yet a fully validated joint fire-and-coverage improvement**: do not silently merge these two regressions into the old eight-seed table or claim the coverage issue is solved. Gate weights remain frozen pending review of this tradeoff. The next training change should evaluate L/QH/QR forks from the same actual state with a common continuation and sufficiently long fire/coverage credit horizon, not reuse a time-indexed reference trajectory as if it were a same-state advantage. Keep an explicit coverage guardrail and the same planner/acceptance rules in both arms; establish generalization on prespecified fresh seeds with all outcomes retained.

## Definitions, audit, and reproduction

Fire-affected cells is the existing cumulative `burned_cells` endpoint (includes active, burned-out and extinguished cells), not just burned-out cells. Mean coverage and mean exploration average all 600 post-step observations. Fusion = 0.5 × mean coverage + 0.5 × mean exploration. An empty public actionable-fire list does not imply a globally extinguished environment.

The five pre-run checks passed (three planning-loop tests plus two three-action tests). `replay_audit.json` exactly replays all four episodes: public contexts/answers, gate actions, rewards, every metric step, personnel events, final environment/RNG state, added survey history, source and checkpoint hashes. All four initial states match their respective historical seed/index. The immutable original driver was not changed by replay.

Use `report/requests.csv` for network failures versus horizon censoring: the final gate request on 19200009 reaches step 600 without execution and is **horizon-censored**, not a network failure, even though the legacy aggregate `failed` count includes it. Both 19200008 arms have one real network failure; neither 19200009 arm does.

Artifacts: `comparison.csv`, `before_after.csv`, `paired_differences.csv`, `curves.csv`, `requests.csv`, `personnel_events.csv`, `receipt_repairs.csv`; `paired_lines.png/.pdf` and `before_after_fire_lines.png/.pdf`. The regional and spatial traces were generated **only after all planning was finished**, for disjoint nearest-initial-fire accounting, not planner inputs or causal attribution.

```bash
.venv/bin/python -m workspace_snapshot.experiments.joint_control.planning_loop_report
```
