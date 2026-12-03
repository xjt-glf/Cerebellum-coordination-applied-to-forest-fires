# 02 固定 10 步延迟下的七组调度实验

三个场景 19001000–19001002，各七组，共 21 条完整 600 步历史轨迹。环境版本为 `async_fixed10_live_links_telemetry_v1`，全部七组当时统一重跑过，本次只整理已有记录。

组别：纯 RL、H3、持续请求／旧计划等待、持续请求／RL 等待、交替调度、随机调度、人工状态门控。人工门控没有固定请求配额；RL/H3 只输出任务标签，大模型提供完整无人机及人员规划。

- [三场景 3×3 折线图（PNG）](figures/fig02_trajectories_3x3.png) · [PDF](figures/fig02_trajectories_3x3.pdf) · [SVG](figures/fig02_trajectories_3x3.svg)
- [平均过火、融合及请求曲线](figures/fig02_mean_outcomes_and_requests.png)
- [逐场景表](tables/per_scene.md) · [CSV](tables/per_scene.csv) · [均值表](tables/means.md) · [LaTeX](tables/means.tex)
- [逐步绘图数据](tables/time_series.csv.gz)

![七组曲线](figures/fig02_trajectories_3x3.png)

人工门控三场景平均过火 **571.67** 格、融合 **76.76%**，均为七组最好；相对纯 RL 过火减少 **8.63%**，融合提高 **2.60 个百分点**。请求分别为 **18、17、11** 次，总计 46 次；持续请求组总计 60 次。

保留例外：场景 19001001 的 H3 为 631 格，人工门控为 636 格。人工门控的平均融合只比交替调度高约 0.16 个百分点，却平均多请求 3.33 次。不是等请求预算实验。

## 可支持的结论

“固定延迟下，状态相关的请求选择在这三个开发场景中取得了更好的平均任务表现，说明研究轻量门控具有可行性。”

本组没有训练门控网络，不能作为 PPO 有效性的证据；人工门控推理的实际耗时没有计入仿真。各策略产生不同的规划内容，因此平均差异也不能全部归因于请求时刻。

## 协议限制

RL 本地周期及 RL 等待期会发送 `auto` 并取消人员任务；旧计划等待组保留任务，二者的差别不只是无人机策略。还有当时保留的人员边界运动缺陷。耗尽无人机通信已被禁用，高层人员遥测有陈旧信息处理，但低层 actor 仍有历史特权输入。

后续 PPO 实验修复了人员任务持久化和边界问题，并引入可变延迟，所以本组各方法的绝对数值不能直接拿去和实验 3 比高低。

来源：[原报告](../sources/output/async_gate_pilot_20261105/README.md)、[预登记协议](../sources/output/async_gate_pilot_20261105/preregistered_config.json)、[已有全量复放核验](../sources/output/async_gate_pilot_20261105/replay/audit.json)。
