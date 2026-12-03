# 五种子指令验证器对照实验

本目录保存 2026-11-10 追加的全部 15 条评测轨迹：5 个预先固定的新种子 × 3 组 × 600 步。评测过程中没有训练、调阈值或替换权重。

优先阅读 [完整结果与解释](analysis/report.md)，查看 [五行三列折线图](analysis/five_seed_curves.png) 或 [矢量 PDF](analysis/five_seed_curves.pdf)，数据表见 [all_runs.csv](analysis/all_runs.csv)。

平均累计过火：纯 PPO 门控（成功返回全采纳）518.4；PPO + 冻结训练验证器 512.6；PPO + 会话助理验证器 522.4。期望的“助理 < 训练验证器 < 纯 PPO”没有达到。所有五个新种子均保留，不能把只改善的场景挑出来作为主结果。

旧第二场对应种子 19022001，按用户要求排除出旧主汇总。原始数据与旧报告保留，未证实数值错误；排除原因与保留两场的汇总见 [previous_exclusion.json](previous_exclusion.json) 和 [previous_inclusion_table.csv](previous_inclusion_table.csv)。新结果不与选择后保留的旧数据混算。

## 可审计记录

- `config.json`、`PROTOCOL.md`：事先固定的种子、模型参数哈希、时序、动作约束与局限。
- `public_prompts.jsonl`、`responses.jsonl`：请求时公开快照与助理实际手写的完整规划；相同快照严格共用规划。
- `public_verifications.jsonl`、`verification_responses.jsonl`：返回时可见状态、实际模拟时延、明确的整单采纳/拒绝及理由。
- `private/metrics.jsonl`、`private/<key>/*`：评测结束后公开的最终指标及逐物理步轨迹；运行时禁止规划者/人工验证器查看这些结果。
- `audit.json`、`audit_replay.log`：完整性与逐步精确重放结果。
- `analysis/manifest.json`：报告生成时的数据和实现文件 SHA-256。

从仓库根目录重放已有指令（不生成新规划、不重新训练）：

```bash
.venv/bin/python -m workspace_snapshot.experiments.command_validator.audit_followup --replay
.venv/bin/python -m workspace_snapshot.experiments.command_validator.report_followup
```

人工验证并非真值或 oracle。它与规划者是同一会话助理，只能按请求快照、返回快照和已发生延迟决定，不能编辑整单，也不能预看分叉结果。低层既有特权特征、动作相关随机消耗、单一训练初始化和小样本局限见完整报告。
