# Mac 在线 PPO 门控可训练性试验

本模块在 Apple M2 / 16 GB 上验证：真实环境 rollout → 会话助理的完整公开观测规划 → 模拟时延交付 → 物理任务奖励 → on-policy PPO 更新 → 冻结测试。历史 68 条人工门控标签不参与训练。

已完成 3 个训练回合、3 次 PPO 更新及 5 个测试对照。本轮规模只有 1800 个训练物理步，不能把最终权重称为成熟门控；按最终测试状态计算的请求概率仍接近 50%。

## 运行产物

目录：`output/mac_gate_online_20261107`，相对于仓库根目录。

- `gate_initial.pt`、`gate_update_001.pt` 至 `003.pt`、`gate_last.pt`：模型与优化器状态。
- `config.json`、`feature_schema.json`、`planner_protocol.txt`：参数和输入输出协议。
- `public_prompts.jsonl`、`responses.jsonl`：精确请求上下文与会话助理明确编写的回复。
- `training_updates.jsonl`：12 个实际优化器步骤的损失、梯度和权重哈希。
- `audit.json`：8 个回合及 3 次 PPO 更新的独立重放结果。
- `report.md`、`evaluation_curves.png`：结果及边界说明。
- `private/`：真值评测、未来时延、完整驱动器快照。**不可作为规划器输入。**

源提交为 `53ee9a21820b7f58b999d198087d4cba18c60f7a`；其他服务器 agent 报告的 `586b644c` 不在已获取的远端 master 中，本模块没有假称使用那个未推送的实现。

## 本机命令

从仓库根目录执行，已验证解释器为 `/tmp/brain_upload_check_20261107/bin/python`。该环境是临时目录；重启或清理后按产物中的 `requirements-lock.txt` 重建环境。

```bash
python -m unittest workspace_snapshot.experiments.mac_gate.test_mac_gate -v
python -m workspace_snapshot.experiments.mac_gate.audit
python -m workspace_snapshot.experiments.mac_gate.report
```

冻结协议测试需要以 `output/mac_gate_online_20261107/runtime` 为工作目录运行：

```bash
python -m unittest experiments.async_gate.test_protocol -v
```

完整试验已经结束。`python -m workspace_snapshot.experiments.mac_gate.run` 会读取当前状态并返回 complete，不会自动开始新训练；`--start` 会拒绝覆盖已有驱动器。下一轮要单独设置新的输出目录和预注册种子/预算，不能删除已有数据后冒充同一次连续训练。

在活跃试验中，会话助理协作流程为：

1. `python -m workspace_snapshot.experiments.mac_gate.show` 仅展示公开待答快照。
2. 助理阅读每个实际快照，亲自输出无人机任务/目标和人员任务/路线；不可读取私有目录生成计划。
3. 将 `{"ticket-id":{"uavs":[...],"people":[...],"review":"..."}}` JSON 通过 stdin 交给 `python -m workspace_snapshot.experiments.mac_gate.submit`。
4. 运行 `python -m workspace_snapshot.experiments.mac_gate.run` 推进，直到下一个请求或完整回合结束。驱动器在训练回合结束时实际调用 PPO 更新。

submit 只检查与封装助理明确编写的 JSON，不生成计划。只有完全相同的公开上下文哈希可共用同一回复；show 会把相同快照聚合展示。轨迹分叉后必须读取新的上下文作答。没有回复时停在请求处，不以启发式或历史相似答案假装大模型。

## 模型与优化

415 维固定缩放特征 → Linear(128)+Tanh → Linear(64)+Tanh → actor(2) / critic(1)，61,699 参数，CPU。门控动作是 L（RL 执行 20 步）和 QR（请求、等待、返回执行 20 步）；当前是周期门控，不是逐物理步重新请求的最终架构。

公共输入包含无人机状态、人员最后已交付遥测及年龄、人员任务进展、已知火场和未知区域摘要、当前 RL 候选动作、请求历史、可见网络公告与不确定时延预测。未来实际延迟和隐藏火场不作为门控输入。训练奖励允许由评估器计算真实任务后果，奖励通道不回传到规划器状态中。

每个物理步：

`0.5*(coverage+exploration)/600 - 0.5*delta_burn/500 - new_depleted - 0.1*long_disconnect_fraction/600`

每次请求再扣 0.001。gamma=1；GAE lambda 按真实持续步数为 `0.997**duration`；每个完整回合一个 batch，4 epochs、Adam 3e-4、clip=0.2、entropy=0.02、value=0.5、grad_clip=0.5。无监督 warm start，无伪造 rollout。

训练种子 19004000/19004001/19004002，测试种子 19005000。最终 checkpoint 在测试前冻结。测试组 R/H/A/B/gate 分别为纯 RL、H3、始终请求且等待沿用旧计划、始终请求且等待用 RL、最终随机采样门控。各组共享环境与合成网络机制；没有根据测试结果回调超参数。

## 时延与环境版本

固定信号站 (0,50)，120 格内最近的活跃无人机为网关。

`D = ceil(1 + 2*(distance/50)^2 + 12*network_busy + sum(2 exponential(0.25)) + max(1,6+12*server_busy+normal(0,1)))`

网络/服务繁忙状态是独立随机序列，低→高概率 0.02，高→低概率 0.10。网络公告每 10 步更新；服务队列对门控不可见，预测器以独立 Monte Carlo 和固定先验给出均值/p50/p90/超时概率。失败概率随距离增加。未来噪声不进入公共预测；外生序列按场景种子生成，私有请求噪声按种子、请求时刻和网关 ID 生成。

超时 40 步，恰好 40 步可采纳；终止 600 步优先。失败/超时退回 RL。真实耗时与合成仿真延迟分开记录。未校准真实无线网络，不支持多个并发大模型请求，也未处理途中网关掉电。

runtime.py 从已归档项目创建隔离的可校验运行副本，修复人员边界坐标和同格连续移动；冻结档案本身不改动。R/H/A/B/gate 均使用同一修订版。局部 RL 切换只更新 UAV，不无条件清空人员计划；断联、过期、完成、覆盖内交付规则保持。

旧低层 actor 的部分输入仍含真值派生量，不能据此宣称整个系统信息完全公平；此次冻结用于验证训练可行性。正式研究需再审计/替换这些输入，并重新跑所有基线。

## 验证与限制

新增测试验证边界角落可达、人员指令保持、公共输入不随隐藏状态/未来队列变化、延迟边界、真实参数更新、600 步完整隐藏状态分叉回放。audit.py 从种子和精确保存的回复重建每个实际试验回合，比较公开提示、动作/特征/奖励、每步指标、人员事件、请求时序，重算三次 PPO 后核对 checkpoint 哈希；审计不会请求新答案，也不会改原始日志。

这份试验只证明能训。单个测试场景、单次初始化、69 个训练决策、近 0.5 的请求概率，不支持“学会门控”或“优于所有基线”的结论。人工规划可以提供真实闭环数据，但无法靠训练脚本自动调用聊天助理来无人值守扩展。要规模化需接入可靠的规划 API/本地服务，或明确区分代理规划器实验。

## 后续：助理示范模仿训练

`teacher.py` 每次只展示公开观测，由会话助理亲自选择 L/QR；选 QR 时同一人还要针对该快照给出无人机与人员的完整计划。保留所有决策、理由和经过环境推进的记录，并按 `ticket` 和公开快照哈希核验。它采集的是教师控制下的轨迹，不把离线样本冒充 PPO。数据位于 `output/mac_gate_teacher_20261107`；种子划分必须按模型版本查看，不要使用历史记录中的 `split` 字段。

`imitate_relational.py` 基于公开快照重算 541 维输入，加入候选任务与人员编号的对应、公开遥测及几何距离，再做监督行为克隆。它保留了 415 维基础输入里的可变延迟预测，但没有把真实未来延迟、私有真值输入门控。`gate_relational_v2.pt`、`relational_v2_training.json` 是冻结模型和拟合记录；`heldout_relational_v2.json` 是其冻结后的留出教师轨迹一致率，不是闭环效果。

`compare_imitation.py` 在指定的新种子上执行完整闭环，组别为 RL、H3、总是请求且等待用 RL、冻结门控；对于需要大模型计划的快照，由会话助理逐条读取并作答，不能由脚本生成或假装已调用。可用以下命令启动新目录，接着检查其中 `pending.json` 并通过 `--answer` 指定手工编写的计划文件恢复：

```bash
python -m workspace_snapshot.experiments.mac_gate.imitate_relational
python -m workspace_snapshot.experiments.mac_gate.compare_imitation --start --v2-only \
  --seed 19007001 --root output/mac_gate_teacher_20261107/example_new_run
python -m workspace_snapshot.experiments.mac_gate.compare_imitation \
  --root output/mac_gate_teacher_20261107/example_new_run --answer /path/to/reviewed_plan.json
```

请不要用已有目录重复 `--start`；评估模型在开始之前需冻结、明确测试种子与历史使用情况。模型选 L 或 QR 是每个决策周期而非每个物理步；候选动作实施期间不会逐步重新判断。模拟时延尚未用真实通信测量校准，低层 actor 的部分输入仍包含真值派生信息，整个系统不能宣称严格信息公平。
