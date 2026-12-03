# 置信度校验器阶段存档

> **2026-11-27 更新**　已按下文存档恢复，完成两轮后续在线 PPO 并冻结校验器。见[训练记录](TRAINING.md)。下文保留 11 月 18 日暂停时的状态。

2026-11-18 19:33 用户要求暂停。规划站、训练、分叉采样和基线进程均已停止。工作目录为 `/Users/xiangjutao/Desktop/brain`。

## 已保存

- 请求门控仍为原冻结版本 `ranked1`。校验器第一轮在线 PPO 权重为 [initial_ppo.pt](models/initial_ppo.pt)，可加载，SHA-256 为 `e88d4c358d59d188728a5db7a4118c06d2aefbfc5df9df8d83d3e47ca82d7f1d`。
- [第一轮训练日志](train/initial_ppo.json) 记录 8 个训练场景、54 次成功回令上的二选一决策和 10 次梯度更新。生成该批经验的采样策略相对全部采纳为 1 胜、1 平、6 负，平均多烧 22.5 格。更新后的确定性校验器仍待独立开发评估。
- 已落盘 803 份 GPT-6.1 Sol 直接签发的规划、102 对反事实结果（69 对采用共同本地 RL 续跑，33 对采用冻结 PPO 续跑）、38 条固定时延基线、4 条开发集对照轨迹。另有 16 条首轮训练配对轨迹。[存档清单](audit/pause.json)
- [执行契约复现](audit/contract.json) 覆盖自然、最低和最高时延，在全部采纳时三条轨迹各 600 步完全一致。校验器尚未冻结，正式校验器验收共 900 条，已跑 0 条。

## 用户明确恢复后

保留现有 `train`、`dev`、`sol/answers`、`sol/runs`、`models` 和原 PPO 目录。核验 [实验协议](protocol.json) 和上述哈希。确认原三名同版本规划者重新就绪后移除本轮目录的 `sol/PLANNING_PAUSED`。他们使用 `workspace_snapshot.experiments.return_validator.station` 的 0、1、2 三个工位，按既有盲态协议直接下令。已缓存的相同公开快照直接重用。

从仓库根目录，使用 `.venv/bin/python`，并设置 `RETURN_GATE_PLANNER=sol`、`OMP_NUM_THREADS=1`、`VECLIB_MAXIMUM_THREADS=1`。恢复以下四个任务，每项一个进程，保留各自日志。

```sh
.venv/bin/python -m workspace_snapshot.experiments.return_validator.forks local --workers 4
.venv/bin/python -m workspace_snapshot.experiments.return_validator.forks policy --workers 4
.venv/bin/python -m workspace_snapshot.experiments.return_validator.baselines --workers 6
.venv/bin/python -m workspace_snapshot.experiments.return_validator.pipeline --workers 5
```

已完成的轨迹和分叉组会跳过。中断的轨迹从同一初态和随机流重放，沿用已签发的指令。部分完成的分叉组重放到同一回令锚点、校验哈希后复用已落盘的分叉对。流水线先补完初版校验器的开发评估，再用当前环境的分叉拟合优势并做两轮在线 PPO。恢复时无需再执行历史预训练或第一轮在线 PPO。

只按独立开发结果选择正式候选。候选冻结前保留 50 个验收种子的盲态。验收包含原自然时延面板和五个固定时延面板，均为同一 50 种子 × 3 次配对重复 × 600 步。每表四行，按三次平均的终局过火格数判断逐种子严格胜、平、负。
