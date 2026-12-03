# 论文叙事与证据边界

## 1. 完整规划的价值与延迟代价

优先用实验 1 的同版 v2 两场景表与 `fig01b_v2_two_scenes`。两个场景瞬时大模型均降低过火；延迟后探索与融合下降。原始三场景图保留作历史背景，不将 v1 和 v2 混成同一模型的均值。

可用英文表述：

> In two development scenarios evaluated with the same revised planning loop, instantaneous full planning produced fewer cumulative burned cells than both RL and H3. A 10-step service delay reduced exploration and the combined coverage–exploration score. These observations motivate scheduling decisions that account for both planning capability and response latency.

紧接说明：瞬时和延迟分别请求 30、20 次，比较的是整体运行机制；覆盖率存在已归档的耗尽链路审计；两场景不是统计验证。“延迟与快速策略难分伯仲”最好限定为这两个场景的**平均融合指标数值接近**，不能写成各指标相同或统计等效。

## 2. 状态择机调度的可行性

使用实验 2 的七组均值和完整 3×3 图。

> With a fixed 10-step delay, the manually controlled state-dependent gate achieved the lowest mean cumulative burned area among seven scheduling strategies across three development scenarios. It used 46 requests in total, compared with 60 for each always-request strategy. The experiment provides a feasibility result for state-dependent scheduling rather than a learned-gate generalization result.

同时报告：场景 2 的 H3 过火更低；人工门控和交替组融合差距很小、请求预算不等；不同规划内容与人员任务取消都参与了收益差异。

## 3. 训练一个快速门控

使用实验 3 的冻结 PPO 数据，明确这是修复后的新协议与新评估种子，不沿用实验 2 的旧基线。

> Under simulated variable latency, the frozen PPO gate obtained a mean combined score of 77.91%, compared with 76.56% for pure RL and 76.28% for always requesting the planner. It issued 7.00 requests per episode on average, versus 19.67 for the always-request baseline. Burned area was approximately unchanged relative to pure RL, while exploration remained lower.

说明：只有三个种子和一个训练初始化；延迟预测已输入，但尚无控制实验单独识别延迟输入贡献。不要写成“已经证明可变延迟建模有效”或“已与人工门控等价”。

## 4. 可放入案例分析或附录的内容

- 实验 1 的 v1/v2 全量对照：说明公开反馈、人员执行状态与闭环修正的重要性。保留失败种子，不只展示成功案例。
- 实验 4：完整规划和及时人员干预把单场景过火从 721 降至 463，同时明确调用变多、覆盖降低、融合未超越 H3。
- 实验 5：第一轮 PPO 请求不足的负结果与训练诊断。两轮种子不同，不冒充训练技巧的严格消融。
- 覆盖审计：展示原始数据、同轨迹修正与改变规则后重跑的区别。本任务只做前两者，不补实验。

## 不纳入主对比的更早历史实验

2026-11-04 的早期任务标签互补性试验让 Codex 也只选无人机类别，未发挥人员规划能力，人员认知规则也属于更早阶段；其他更早延迟试验可能保留人员真值访问。它们不能替代本次要求的完整规划四组实验，因此未将其数值加入主表。原资料仍留在原工作区，没有删除。

## 全局限制

各阶段物理/通信/人员协议不同；相同 seed 不意味着同一个处理后的实验条件，也不意味着同步外生随机事件带。用户可见门控与大模型使用公开观测，但共享低层 actor 仍有历史特权输入。人工规划者不是盲化 API，真实推理时延未测量；合成延迟不是实测网络模型。所有图展示单次历史轨迹或少量场景的等权均值，不提供显著性或泛化保证。

这些材料可以支撑开发实验叙事、方法动机和初步结果；目前不构成已完成全部正式论文验证的声明。
