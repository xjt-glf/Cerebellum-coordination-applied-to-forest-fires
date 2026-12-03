# 稳健门控计划（2026-11-17）

目标：600 步自然可变延迟下，超过 80% 的新场景种子严格优于持续调用完整能力大模型，且平均过火格子更少。当前尚未达到，未启动本计划的新训练任务。

实施路线：[详细文档](../../workspace_snapshot/docs/门控系统超过80%种子胜率_实施路线_20261117.md)。预注册种子、重复次数和判胜规则：[preregister.json](preregister.json)。统计门槛计算：[win_rate_calculations.json](win_rate_calculations.json)。验收器单元测试：[winrate_tests.log](winrate_tests.log)。

第一项诊断已完成：在旧失败种子 19030000 上，冻结模型后把随机验证改为最大概率决策或全部采纳，最终过火格子从 772 降到 691，但持续调用为 581。两个新配置的完整轨迹相同，不能算两次独立证据。下一步先拆分请求时机与等待控制的贡献，再以强持续调用参考策略训练三动作门控；验证器证明增益后再接回。

诊断数据：[comparison.csv](../joint_control_ablation_20261117/report/comparison.csv)；折线图：[ablation_lines.png](../joint_control_ablation_20261117/report/ablation_lines.png)；重放审计：[replay_audit.json](../joint_control_ablation_20261117/replay_audit.json)。

最终测试尚未运行。50 个种子、每个 3 次配对重复；场景平均过火格子严格更少算赢，平局不算。41/50 是观察胜率超过 80%；45/50 才使单侧 95% 精确二项下界也超过 80%。失败结果不删除，最终集不用于挑模型。
