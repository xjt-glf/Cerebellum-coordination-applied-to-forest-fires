# 05 PPO 训练诊断与负结果

保留第一轮 PPO 的全部 15 条评估轨迹，以及第一、第二轮训练日志。用于解释为何采用当前冻结版本，也避免只留下最好的训练结果。

- [两轮训练诊断图（PNG）](figures/fig05_training_diagnostics.png) · [PDF](figures/fig05_training_diagnostics.pdf) · [SVG](figures/fig05_training_diagnostics.svg)
- [训练指标 CSV](tables/training_updates.csv)
- [第一轮 PPO 三场景对比](figures/fig05b_trajectories_3x3.png)
- [第一轮平均结果与调用曲线](figures/fig05b_mean_outcomes_and_requests.png)
- [第一轮逐场景表](tables/per_scene.md) · [均值表](tables/means.md) · [逐步数据](tables/time_series.csv.gz)

![训练诊断](figures/fig05_training_diagnostics.png)

第一轮：24 个训练场景、14,400 物理步、602 个门控选择、12 批更新。后段请求概率降低，三个评估场景分别仅请求 2、6、1 次，平均融合 76.65%，低于当轮原模仿门控的 78.09%。

第二轮：16 个训练场景、9,600 物理步、398 个门控选择、8 批更新。初始价值头校准后，以参考策略 KL 约束和熵项训练，得到实验 3 的固定 checkpoint。

**两轮训练与评估种子不同。** 图中的回报是每批两个不同场景的采样回报，不是固定验证集学习曲线；不能仅凭这些曲线证明收敛或把两轮差异归因于 KL 项。第一轮在第 4 批之后校准价值头，第二轮在训练开始前校准。历史 `clip_fraction` 日志统计阈值与实际裁剪阈值不一致，本图不使用该列；已保存权重及训练损失不受该日志问题影响。

论文可将本组作为失败模式与训练稳定性讨论；若要声称某个训练技巧的独立贡献，需要另外的受控消融，不能用本目录替代。

来源：[第一轮原报告](../sources/output/mac_gate_ppo_from_imitation_20261107/report.md)、[第一轮日志](../sources/output/mac_gate_ppo_from_imitation_20261107/training_updates.jsonl)、[第二轮日志](../sources/output/mac_gate_ppo_anchored_20261107/training_updates.jsonl)。
