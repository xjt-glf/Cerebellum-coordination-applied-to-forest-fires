# 01 完整大模型规划与延迟

目的：展示完整规划能力的价值，以及服务延迟如何削弱综合表现。原始数据来自 `output/closed_loop_v2_20261104/`，本目录从其指标及逐步轨迹重新整理。

## 推荐引用

- [两个同为 v2 的场景对比图（PNG）](figures/fig01b_v2_two_scenes.png) · [PDF](figures/fig01b_v2_two_scenes.pdf) · [SVG](figures/fig01b_v2_two_scenes.svg)
- [同版逐场景表](tables/v2_two_scene_metrics.md) · [CSV](tables/v2_two_scene_metrics.csv) · [LaTeX](tables/v2_two_scene_metrics.tex)
- [同版两场景均值](tables/v2_two_scene_means.md)
- [原三场景结构的 3×3 图](figures/fig01_four_arm_3x3.png)：明确标注第一行历史 v1，后两行 v2；不能无条件汇总三行。

![四组对比](figures/fig01b_v2_two_scenes.png)

两个 v2 场景中，瞬时大模型过火分别为 **503、415**，RL 为 **657、472**，H3 为 **582、503**；延迟大模型为 **572、433**。两场景平均瞬时大模型过火比 RL 少 18.69%，比 H3 少 15.39%。延迟相对瞬时增加 69、18 个过火格子，平均探索率分别下降 8.51、6.56 个百分点。

瞬时组每 20 步规划，共 30 次；延迟组冻结请求时观测，沿旧计划等待 10 步，再执行 20 步，共 20 次。决策数不同是运行机制的一部分，不能把全部差异单独归因于信息过期。

## 完整历史与补充核查

- [原 v1 全部三场景](figures/fig01d_original_v1_all_scenes.png)：保留后两个不利案例，避免只展示第一个成功种子。
- [v1 → v2 决策闭环改进](figures/fig01c_feedback_revision.png)：两场景瞬时过火 741 → 503、558 → 415；这是反馈与规划系统改进，不是单独的模型权重提升。
- [覆盖率敏感性图](figures/fig01e_coverage_sensitivity.png) · [敏感性数据](tables/coverage_sensitivity.csv)。种子 19001002 瞬时 v2：原覆盖 98.68%，剔除耗尽无人机贡献后 96.27%；原融合 81.78%，审计后 80.58%。过火和探索不变。仅核查同一条轨迹，未模拟新的地图共享动力学。
- [全版本指标](tables/all_versions.md) · [全部逐步绘图数据](tables/time_series.csv.gz)。共 16 条唯一轨迹，包括 6 条 RL/H3、6 条 v1 大模型、4 条 v2 大模型。

## 论文表述

建议：“在两个相同规划版本的开发场景中，完整瞬时规划均取得更低的累计过火；引入 10 步服务延迟后，探索及融合指标下降，说明请求时机与执行时效需要联合考虑。”

不要写：“大模型在所有场景、所有指标都优于 RL/H3”或“延迟大模型与 RL/H3 已被证明等效”。种子 19001001 的瞬时融合仍低于 RL，且样本量很小。原始环境允许耗尽无人机参与覆盖，不能把本组当作后续修复版本的统一基线。

来源：[原报告](../sources/output/closed_loop_v2_20261104/README.md)、[版本清单](../sources/output/closed_loop_v2_20261104/manifest.json)、[已有复放与覆盖审计](../sources/output/closed_loop_v2_20261104/replay_audit/audit_summary.json)。本次没有执行复放。
