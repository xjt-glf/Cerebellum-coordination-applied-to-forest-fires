# Frozen three-action PPO: five-scene four-arm follow-up

All five seeds were fixed before rollout. All 20 trajectories ran for 600 physical steps (12,000 total); every result is retained. There was no new training, no optimizer, no checkpoint selection, and no environment change in this follow-up. The verifier accepts all legal successful returned plans, so this is a **three-action gate comparison**, not a learned gate-plus-verifier result.

## Results

| Seed | RL | H3 | Always LLM | Three-action PPO | PPO minus always |
|---|---:|---:|---:|---:|---:|
| 19200006 | 517 | 583 | 507 | 502 | -5 |
| 19200007 | 478 | 473 | 449 | 428 | -21 |
| 19200008 | 536 | 473 | 443 | 485 | +42 |
| 19200009 | 524 | 536 | 531 | 532 | +1 |
| 19200010 | 532 | 621 | 581 | 564 | -17 |

PPO versus always-LLM: 3 wins, 0 ties, 2 losses on final fire-affected cells. Strictly lower than all three comparators on 2/5 scenes. These are five development seeds with one seeded policy sample per scene, not a sealed final test or proof of a population win rate above 80%.

| Controller | Mean fire cells | Mean coverage | Mean exploration | Fusion | Mean requests |
|---|---:|---:|---:|---:|---:|
| RL | 517.40 | 91.89% | 66.29% | 79.09% | 0.00 |
| H3 | 537.20 | 91.33% | 67.00% | 79.16% | 0.00 |
| Always LLM / hold plan | 502.20 | 94.14% | 54.51% | 74.33% | 18.40 |
| Three-action PPO | 502.20 | 95.34% | 52.73% | 74.03% | 18.20 |

Read coverage, exploration and fusion alongside fire area. Fusion is 0.5 × average coverage + 0.5 × average exploration. A smaller final fire area can coexist with slower extinction of an isolated residual pocket; the time when the public active-fire list becomes empty is not the same endpoint. “No public active fire” also does not imply a globally fire-free map.

## Protocol

- Seeds: 19200006, 19200007, 19200008, 19200009, 19200010. Seed 19200005, which had only a canceled step-zero initialization in the previous pilot, was not reused.
- Frozen source: `output/three_action_gate_20261117/frozen.pt`. Policy hash: `ecca305dcc6a810a91af9c77b8a000d01cb897aec91339fd729fdbd0e352af38`.
- RL and H3 both assign UAV task labels through the same existing target resolver and frozen low-level actor; personnel move autonomously from their private maps. They do not receive handcrafted LLM personnel commands.
- Both LLM arms receive equal planning effort from the same assistant, using only their own immutable public snapshot, predicted variable delay and delivered telemetry. Plans include UAV tasks/targets and personnel missions. No scripted surrogate brain, true-fire planning input, future sampled delay, or outcome-based seed removal is used.
- The reference always requests and holds valid old commitments while waiting (cold start uses RL). The PPO gate samples L/QH/QR from its frozen distribution. L runs protected local RL for 5 steps; QH holds valid old commitments during a request; QR uses the common protected RL waiting executor. Successful returned plans execute for up to 20 steps, timeout 40.
- Pure RL/H3 recompute assignments every 5 steps, matching the local decision interval, with the shared charge-continuation protection. The gate is a cycle-boundary controller, not a per-physical-step preemptive gate.
- The environment, personnel private-map communication, energy rules and low-level actor are identical across arms. Initial state hashes match within every seed. The existing shared low-level observation design is unchanged; public-information claims here specifically concern high-level gate/planner inputs.
- Latency uses the unchanged synthetic distance/network/server model and a seed/time/gateway keyed private sample. Different schedules can encounter different delays. Public forecasts never contain the future private request sample.
- The gate and manual plans adapt separately after trajectories diverge. This evaluates complete closed-loop systems, rather than isolating a gate effect from all planner variation.

## Audit and artifacts

`replay_audit.json` verifies all 20 trajectories from the frozen checkpoint and recorded plans: public hashes, actions/probabilities, every metric/reward step, personnel events, final state/RNG, source hashes, and unchanged weights. Horizon-censored requests are separated from network failures and timeouts in `report/requests.csv` and `report/comparison.csv`. Baseline L counts denote fixed local decisions, not sampled gate decisions.

- `report/comparison.csv`: all 20 final results, delay statistics, task/coverage diagnostics.
- `report/paired_differences.csv`: all five seed comparisons.
- `report/five_scene_lines.png` / `.pdf`: five rows × three metrics, four lines per panel.
- `report/mean_lines.png` / `.pdf`: equal-weight scene means; shading is ±1 population standard deviation across these five scenes, **not a confidence interval**.
- `report/curves.csv`, `requests.csv`, `request_gaps.csv`, `gate_decisions.csv`, `personnel_events.csv`: inspectable evidence.
- `private/<episode>/`: original 600-step traces, metrics and execution records.
- `public_prompts.jsonl`, `responses.jsonl`: immutable public inputs and assistant plans; exact full-context repeats may reuse the same answer.

Reproduce the replay/export without training or obtaining new plans:

```bash
.venv/bin/python -m workspace_snapshot.experiments.joint_control.four_arm_report
```

The earlier three-pair trained pilot and its 22-trajectory audit remain separate in `output/three_action_gate_20261117`.
