# Three-action PPO pilot — 2026-11-17

This is a completed training run followed by three frozen, paired, 600-step evaluations. The gate actually received PPO updates. The verifier was disabled as a learned decision maker: every legal successful return was accepted. This is a development pilot, not evidence that the system wins on more than 80% of unseen seeds.

## Paired evaluation

| Seed | Cohort | PPO fire-affected cells | Always-LLM cells | Difference | PPO mean coverage | Always mean coverage | PPO mean exploration | Always mean exploration | Requests PPO / always |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 19200003 | New development | 448 | 451 | −3 | 96.28% | 98.93% | 54.07% | 51.59% | 18 / 19 |
| 19200004 | New development | 469 | 469 | 0 | 92.92% | 96.72% | 55.69% | 56.01% | 18 / 19 |
| 19030000 | Previous failure | 588 | 592 | −4 | 93.12% | 96.90% | 48.60% | 45.88% | 18 / 20 |

Two small fire-area wins and one tie. Coverage is lower in all three pairs, by 2.65, 3.80, and 3.78 percentage points. All satisfy the preregistered *reporting target* of no more than 5 points of coverage loss; this is not a hard constraint enforced by the controller. The fusion metric is 0.5 × time-average coverage + 0.5 × time-average exploration, and is lower for PPO in all three pairs. The pilot does not support a claim of comprehensive superiority.

Seed 19200003's reference lost one aircraft after repeated charging commands failed to produce useful movement. PPO lost none. Both arms lost none on the other two seeds. Preserve this execution failure in the result; it is not grounds for deleting the seed. The failed-request aggregate also includes requests that do not return before step 600; use the exported status field to distinguish network failure, timeout and horizon censoring.

## What was trained

- Eight training seeds, 19100000–19100007; eight policy trajectories and eight matched reference trajectories, all 600 steps: 9,600 physical steps.
- Four PPO updates, 179 sampled policy decisions, 38 actor optimizer steps. Actor parameters changed at every update. Rollout log-probabilities were verified before each update.
- Five distinct checkpoints including initialization; `frozen.pt` was selected before evaluation. There were no evaluation-time optimizer updates or outcome-based checkpoint selection.
- All eight training policy returns were below their respective references. Training is operational, but these logs do **not** establish convergence or a reliably better policy.

Actions: `L` runs protected local RL for 5 physical steps; `QH` requests a plan and retains valid old commitments while waiting; `QR` requests a plan and uses the shared protected RL executor while waiting. A successful returned plan executes for up to 20 steps. Before the first accepted plan, QH has no distinct meaning and its probability mass is folded into QR. An unavailable link permits only L. Selection uses a seeded categorical distribution in both training and evaluation.

The gate acts at cycle boundaries. It does not reconsider the request during an outstanding request or during the 20-step formal window. It is therefore **not yet the originally envisioned per-physical-step preemptive gate**.

## State, network and reward

The 1,057-dimensional state comprises the previous 1,021 causal public features plus 36 indicators comparing QH/QR waiting candidates, link risk, stale personnel telemetry, task progress, low energy, and predicted mean/p90 delay. Previous successful adoption age and delivered mission feedback are included. Actual future sampled delay and true fire maps are excluded from the gate and manual planner input. Candidate coverage is a straight-line public-geometry approximation, not a privileged simulator forecast.

The previous state encoder (541 → 128 → 64) and mission encoder (480 → 128 → 64) are frozen. A trainable risk encoder (36 → 32, Tanh) joins them, followed by a 160 → 3 actor head. The separate 1,057 → 64 → 32 → 1 critic cannot modify actor representations. The critic is fitted for diagnostics but is not the baseline used in these actor updates.

Per-physical-step reward:

```text
− new_fire_cells / 100
− 0.5 × (1 − coverage) / 600
+ 0.025 × exploration / 600
− 0.5 × newly_depleted_aircraft
− 0.1 × fraction_of_personnel_disconnected_over_20_steps / 600
```

A request additionally costs 0.0001. The actor uses undiscounted full-episode returns minus a paired-reference return indexed at the same physical time. Both trajectories start at the same initial scene; after divergence they are **not at the same state**. This is an action-independent reference control variate, not an exact counterfactual Q-value or supervised teacher label. PPO uses learning rate 0.001, clipping 0.15, entropy 0.01, at most 12 epochs and exact categorical KL early stopping at 0.015. There is no duration division or global mean subtraction from the advantages.

The reward balances objectives rather than imposing strict lexicographic fire priority: a 10-point average coverage difference has about the weight of five additional fire cells, and an aircraft depletion costs the equivalent of 50 cells. Report the actual metrics, not just reward. The legacy `metrics.reward_components` field comes from the environment wrapper; use `reward_steps.json` and `ppo_return` for the reward actually used here.

## Protocol and interpretation

Both arms use the same frozen runtime, low-level actor, terrain, initial scene, personnel private maps and communication rules, with identical planning rights. The assistant manually reviewed each immutable public request snapshot, including tasks, advice, personnel movement, telemetry age and predicted delay, with equal effort in both arms. Exact matching public-context hashes may reuse the identical answer. Plans are not generated by a scripted fallback.

Latency is the existing synthetic distance/network/server process, with a public distributional prediction and a private request sample. Each request is keyed by seed, snapshot time and gateway. Since controllers choose different times and change positions, they need not receive identical realized delays. Current fire dynamics and the argmax low-level executor are deterministic after initialization; each execution checks that global and environment dynamic RNG streams remain unchanged. This does not make different request schedules equivalent.

The experiment compares complete adaptive systems, including the assistant's distinct responses to each branch. It does not isolate the gate from all planner variability. The legacy shared low-level actor/environment observation design was not redesigned in this pilot; claims about strictly public information apply to the high-level gate and assistant, and should not be expanded into an independently audited claim about every legacy low-level feature.

Remaining practical issues include premature relay reassignment during RL waiting, imperfect charge handover, and personnel containment targets that become inaccessible or lose their supporting link. The old failed seed now wins narrowly under this matched comparison, but that does not establish that the gate alone caused the improvement over historical runs with other planners or protocols.

## Audit and recovery records

The report generator replays all 22 completed trajectories from saved checkpoints and manual plans. It checks public request hashes, chosen actions and probabilities, sampled delay records, every reward/metric step, personnel events, final state and RNG, source hashes and frozen weights. Inspect `replay_audit.json` for the completed audit rather than inferring success from this document.

Two implementation records are retained:

1. The first update failed before any optimizer step because JSON/list feature round-tripping produced float64 inputs. Restoring explicit float32 fixed it. The final answer and aggregate metric had already been appended before checkpoint persistence, so there is one repeated answer ticket and one repeated aggregate episode record. The audit accepts only an identical answer and metrics identical except wall-clock timing. See `recovery/dtype_fix.json`.
2. The user reduced evaluation from four to three pairs while the second pair was running. The original preregistration is unchanged; `evaluation_amendment.json` records the change. A pickled `__main__` class retained the old seed list and initialized seed 19200005 at step zero. It received no answer and executed no physical step. The class was replaced with the imported amended driver before proceeding with 19030000. Both canceled public tickets are preserved in `recovery/canceled_unstarted_eval.json`; no outcome was available or discarded.

## Artifacts and reproduction

- `frozen.pt`: final trained gate; policy hash `ecca305dcc6a810a91af9c77b8a000d01cb897aec91339fd729fdbd0e352af38`.
- `training_updates.jsonl`: complete optimizer logs and per-training-seed return differences.
- `report/comparison.csv`, `paired_differences.csv`: all three evaluation pairs.
- `report/evaluation_lines.png` and `.pdf`: three scenes × fire area / running-average exploration / running-average coverage, with two lines in every panel.
- `report/training_lines.png` and `.pdf`: training action probabilities and paired return differences. Probabilities are averaged over different batches, not a fixed-state sensitivity test.
- `report/curves.csv`, `requests.csv`, `request_gaps.csv`, `gate_decisions.csv`, `personnel_events.csv`: inspectable traces.
- `private/<episode>/`: original metrics, transitions, reward steps, requests and execution logs.
- `public_prompts.jsonl`, `responses.jsonl`: original public snapshots and assistant plans, with the explicit recovery records above.

From the repository root:

```bash
.venv/bin/python -m unittest workspace_snapshot.experiments.joint_control.test_three_action -v
.venv/bin/python -m workspace_snapshot.experiments.joint_control.three_action_report
```

These commands validate/replay and export; they do not retrain or obtain new planner decisions. The user's subsequent request for five new seeds with RL/H3/always-LLM/PPO is a separate frozen follow-up under `output/three_action_four_arm_20261117`.
