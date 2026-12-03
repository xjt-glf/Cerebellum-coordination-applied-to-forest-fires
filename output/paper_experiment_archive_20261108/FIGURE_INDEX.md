# 全部图表索引

13 张图均来自已有记录。每张提供 PNG、矢量 PDF 和可编辑 SVG。图中的 Human gate 指由 Codex 助理执行的人工指定门控，不是另招募的人类被试。

## 1. 完整规划与延迟

[实验说明与表格](01_llm_planning_and_delay/README.md)

### fig01_four_arm_3x3

[PNG](01_llm_planning_and_delay/figures/fig01_four_arm_3x3.png) · [PDF](01_llm_planning_and_delay/figures/fig01_four_arm_3x3.pdf) · [SVG](01_llm_planning_and_delay/figures/fig01_four_arm_3x3.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Row 1: archived planner v1; rows 2–3: revised planner v2. Do not pool planner versions.  
Legacy coverage includes depleted UAVs: seed 19001002 instant = 98.68%; same-trajectory audit = 96.27%.

![fig01_four_arm_3x3](01_llm_planning_and_delay/figures/fig01_four_arm_3x3.png)

### fig01b_v2_two_scenes

[PNG](01_llm_planning_and_delay/figures/fig01b_v2_two_scenes.png) · [PDF](01_llm_planning_and_delay/figures/fig01b_v2_two_scenes.pdf) · [SVG](01_llm_planning_and_delay/figures/fig01b_v2_two_scenes.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Development scenarios; 30 instant calls vs. 20 delayed calls. Legacy coverage caveat: 98.68% raw vs. 96.27% audited for seed 19001002 instant.

![fig01b_v2_two_scenes](01_llm_planning_and_delay/figures/fig01b_v2_two_scenes.png)

### fig01c_feedback_revision

[PNG](01_llm_planning_and_delay/figures/fig01c_feedback_revision.png) · [PDF](01_llm_planning_and_delay/figures/fig01c_feedback_revision.pdf) · [SVG](01_llm_planning_and_delay/figures/fig01c_feedback_revision.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Same two development seeds; v1 and v2 are separate planning-system revisions, not independent model-training replications.  
Raw legacy coverage shown; the depleted-link audit is provided separately.

![fig01c_feedback_revision](01_llm_planning_and_delay/figures/fig01c_feedback_revision.png)

### fig01d_original_v1_all_scenes

[PNG](01_llm_planning_and_delay/figures/fig01d_original_v1_all_scenes.png) · [PDF](01_llm_planning_and_delay/figures/fig01d_original_v1_all_scenes.pdf) · [SVG](01_llm_planning_and_delay/figures/fig01d_original_v1_all_scenes.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Historical developmental evidence; retains two adverse instant-planner cases. Do not present only the successful first row as a general result.

![fig01d_original_v1_all_scenes](01_llm_planning_and_delay/figures/fig01d_original_v1_all_scenes.png)

### fig01e_coverage_sensitivity

[PNG](01_llm_planning_and_delay/figures/fig01e_coverage_sensitivity.png) · [PDF](01_llm_planning_and_delay/figures/fig01e_coverage_sensitivity.pdf) · [SVG](01_llm_planning_and_delay/figures/fig01e_coverage_sensitivity.svg)

Read-only correction of 145 extra person-steps; no changed communication or map-sharing dynamics were simulated.  
Coverage: 98.68% → 96.27%; fusion: 81.78% → 80.58%. Burned cells and exploration are unchanged.

![fig01e_coverage_sensitivity](01_llm_planning_and_delay/figures/fig01e_coverage_sensitivity.png)

## 2. 固定延迟人工门控

[实验说明与表格](02_human_gate_fixed_delay/README.md)

### fig02_trajectories_3x3

[PNG](02_human_gate_fixed_delay/figures/fig02_trajectories_3x3.png) · [PDF](02_human_gate_fixed_delay/figures/fig02_trajectories_3x3.pdf) · [SVG](02_human_gate_fixed_delay/figures/fig02_trajectories_3x3.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Same fixed-delay protocol within this figure; human gate has no request quota. RL intervals cancel personnel commands.  
Human gate has the lowest mean burned area, but H3 burns fewer cells in seed 19001001; budgets differ.

![fig02_trajectories_3x3](02_human_gate_fixed_delay/figures/fig02_trajectories_3x3.png)

### fig02_mean_outcomes_and_requests

[PNG](02_human_gate_fixed_delay/figures/fig02_mean_outcomes_and_requests.png) · [PDF](02_human_gate_fixed_delay/figures/fig02_mean_outcomes_and_requests.pdf) · [SVG](02_human_gate_fixed_delay/figures/fig02_mean_outcomes_and_requests.svg)

Equal-weight means over 3 scenarios; each method has one rollout per scenario. No inferential intervals.  
Same fixed-delay protocol within this figure; human gate has no request quota. RL intervals cancel personnel commands.

![fig02_mean_outcomes_and_requests](02_human_gate_fixed_delay/figures/fig02_mean_outcomes_and_requests.png)

## 3. 可变延迟 PPO 门控

[实验说明与表格](03_ppo_gate_variable_delay/README.md)

### fig03_trajectories_3x3

[PNG](03_ppo_gate_variable_delay/figures/fig03_trajectories_3x3.png) · [PDF](03_ppo_gate_variable_delay/figures/fig03_trajectories_3x3.pdf) · [SVG](03_ppo_gate_variable_delay/figures/fig03_trajectories_3x3.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Three evaluation seeds; one rollout per method and seed. Personnel missions persist across RL intervals.  
Human gate uses the original planner. Revised human planning is a separate one-scene case study.

![fig03_trajectories_3x3](03_ppo_gate_variable_delay/figures/fig03_trajectories_3x3.png)

### fig03_mean_outcomes_and_requests

[PNG](03_ppo_gate_variable_delay/figures/fig03_mean_outcomes_and_requests.png) · [PDF](03_ppo_gate_variable_delay/figures/fig03_mean_outcomes_and_requests.pdf) · [SVG](03_ppo_gate_variable_delay/figures/fig03_mean_outcomes_and_requests.svg)

Equal-weight means over 3 scenarios; each method has one rollout per scenario. No inferential intervals.  
Three evaluation seeds; one rollout per method and seed. Personnel missions persist across RL intervals.

![fig03_mean_outcomes_and_requests](03_ppo_gate_variable_delay/figures/fig03_mean_outcomes_and_requests.png)

## 4. 改进人工门控单场景

[实验说明与表格](04_revised_human_case/README.md)

### fig04_revised_human_single_scene

[PNG](04_revised_human_case/figures/fig04_revised_human_single_scene.png) · [PDF](04_revised_human_case/figures/fig04_revised_human_single_scene.pdf) · [SVG](04_revised_human_case/figures/fig04_revised_human_single_scene.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Seed 19013001 only; six comparator runs are reused from experiment 03. Both gate decisions and LLM plans changed.  
This is a development-case study, not independent evidence of generalization or a new PPO checkpoint.

![fig04_revised_human_single_scene](04_revised_human_case/figures/fig04_revised_human_single_scene.png)

## 5. 训练诊断与第一轮负结果

[实验说明与表格](05_ppo_training_and_negative_result/README.md)

### fig05b_trajectories_3x3

[PNG](05_ppo_training_and_negative_result/figures/fig05b_trajectories_3x3.png) · [PDF](05_ppo_training_and_negative_result/figures/fig05b_trajectories_3x3.pdf) · [SVG](05_ppo_training_and_negative_result/figures/fig05b_trajectories_3x3.svg)

One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.  
Different evaluation seeds from frozen anchored PPO. The first PPO requests too rarely and does not improve mean fusion over imitation.

![fig05b_trajectories_3x3](05_ppo_training_and_negative_result/figures/fig05b_trajectories_3x3.png)

### fig05b_mean_outcomes_and_requests

[PNG](05_ppo_training_and_negative_result/figures/fig05b_mean_outcomes_and_requests.png) · [PDF](05_ppo_training_and_negative_result/figures/fig05b_mean_outcomes_and_requests.pdf) · [SVG](05_ppo_training_and_negative_result/figures/fig05b_mean_outcomes_and_requests.svg)

Equal-weight means over 3 scenarios; each method has one rollout per scenario. No inferential intervals.  
Different evaluation seeds from frozen anchored PPO. The first PPO requests too rarely and does not improve mean fusion over imitation.

![fig05b_mean_outcomes_and_requests](05_ppo_training_and_negative_result/figures/fig05b_mean_outcomes_and_requests.png)

### fig05_training_diagnostics

[PNG](05_ppo_training_and_negative_result/figures/fig05_training_diagnostics.png) · [PDF](05_ppo_training_and_negative_result/figures/fig05_training_diagnostics.pdf) · [SVG](05_ppo_training_and_negative_result/figures/fig05_training_diagnostics.svg)

Different training seeds and configurations; these are training diagnostics, not matched validation learning curves.  
First PPO recalibrated its value head after update 4; anchored PPO calibrated before training. Historical clip_fraction is omitted (threshold mismatch).

![fig05_training_diagnostics](05_ppo_training_and_negative_result/figures/fig05_training_diagnostics.png)
