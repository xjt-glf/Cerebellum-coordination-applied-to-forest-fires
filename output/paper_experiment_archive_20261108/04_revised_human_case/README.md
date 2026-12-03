# 04 人工门控与完整规划改进：单场景案例

场景 19013001。此次只增加过一条新人工轨迹，其余六条比较轨迹沿用实验 3。此目录归档该既有案例，没有重新运行。

- [单场景三指标折线图（PNG）](figures/fig04_revised_human_single_scene.png) · [PDF](figures/fig04_revised_human_single_scene.pdf) · [SVG](figures/fig04_revised_human_single_scene.svg)
- [对比表](tables/single_scene_comparison.md) · [CSV](tables/single_scene_comparison.csv)
- [逐步绘图数据](tables/time_series.csv.gz)

![单场景复测](figures/fig04_revised_human_single_scene.png)

改进人工门控与规划的过火为 **463** 格，上轮人工为 **721**，纯 RL 为 **504**，PPO 为 **475**。相对旧人工减少 **35.78%**。人员从早期部署、分区围控，到任务受阻后更换接近方向，均有公开观测与逐次决策记录。

代价与限制：调用由 9 次增加为 14 次，覆盖由 98.77% 降至 95.70%，探索由 58.99% 升至 61.98%；融合 78.84%，略低于原人工 78.88%，也低于 H3 的 79.52%。不能写成全面优于所有组。

这是已经查看过结果的失败案例复测，同时改变门控与大模型规划，不能单独隔离二者贡献，不能作为新种子泛化或新 PPO 结果。环境未换版，实际模拟延迟 7–23 步、平均 11 步。终局仍有 12 格正在燃烧，公开火簇列表为空不表示火场全部熄灭。

来源：[原报告](../sources/output/mac_gate_human_recheck_20261107/report.md)、[门控理由及公开帧](../sources/output/mac_gate_human_recheck_20261107/expert_labels.jsonl)、[大模型完整计划](../sources/output/mac_gate_human_recheck_20261107/responses.jsonl)、[原始审计](../sources/output/mac_gate_human_recheck_20261107/audit.json)。
