# 03 冻结 PPO 门控：可变延迟闭环评估

三个评估场景 19013000–19013002，共六组、18 条历史轨迹。组别为纯 RL、H3、持续请求大模型／RL 等待、原模仿门控、第二轮 anchored PPO 门控、原人工门控。PPO 在评估前冻结；人工门控随后补充，未盲化。

- [三场景 3×3 折线图（PNG）](figures/fig03_trajectories_3x3.png) · [PDF](figures/fig03_trajectories_3x3.pdf) · [SVG](figures/fig03_trajectories_3x3.svg)
- [平均过火、融合及调用曲线](figures/fig03_mean_outcomes_and_requests.png)
- [逐场景表](tables/per_scene.md) · [均值表](tables/means.md) · [CSV](tables/means.csv) · [LaTeX](tables/means.tex)
- [逐步绘图数据](tables/time_series.csv.gz)

![PPO 对比](figures/fig03_trajectories_3x3.png)

PPO 三场景平均融合为 **77.91%**，纯 RL 为 **76.56%**，H3 为 **76.52%**，持续请求为 **76.28%**。平均请求为 **7 次**，持续请求为 **19.67 次**，少约 **64.4%**。

PPO 平均过火 **570.33** 格，与纯 RL 的 **570.67** 基本相同；平均探索 **61.19%**，低于纯 RL 的 **63.45%**。相对原模仿门控，PPO 融合更高、调用更少，但过火稍多。保留这些取舍，不写成全部指标领先。

## 训练、模型和延迟

PPO 从模仿门控初始化，使用真实环境回报更新，并有冻结参考策略 KL 约束；16 个完整训练场景、9,600 步、398 次门控选择、8 批更新、32 次优化器更新。不是单纯对人工动作做监督学习。

输入为 541 维公开状态特征，包含预测延迟均值、分位数、故障/超时概率、站点距离及公开拥塞信息；决策为 L 或 QR。模型使用公开预测，不接收真实未来延迟。延迟由距离、合成拥塞、隐藏服务队列和噪声构造，尚未按真实通信数据标定。

环境版本 `mac_gate_cycle_v1_personnel_persistence_boundary_fix`：人员任务在本地 RL 和等待期继续保留，失联或被替换时回退；人员边界运动已修复。所有组使用同版物理和延迟机制。当前决策仍是周期／回包边界门控，不是每步门控。

- [固定 checkpoint 副本](../sources/output/mac_gate_ppo_anchored_20261107/gate_frozen_evaluation.pt)
- [冻结说明](../sources/output/mac_gate_ppo_anchored_20261107/freeze_decision.md)
- [训练配置](../sources/output/mac_gate_ppo_anchored_20261107/config.json)
- [原始报告](../sources/output/mac_gate_ppo_anchored_20261107/report.md)
- [训练日志图与第一轮负结果](../05_ppo_training_and_negative_result/README.md)

只能写成初步闭环结果。三个种子、一次训练初始化，没有证明泛化、统计显著性或延迟输入的独立因果作用；与原人工门控的差距也不能表示与最新规划方式能力相同。最新人工方式只有单场景复测，见[实验 4](../04_revised_human_case/README.md)，未替换本组原人工数据。
