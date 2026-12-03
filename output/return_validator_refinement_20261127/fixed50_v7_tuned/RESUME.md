# 固定 50 种子调优暂停记录

- 全部 150 局原始纯 PPO 可读取，终局平均过火 517.30 格。原 50 种子，每种子 3 条通信流，自然时延，每局 600 步。
- 已独立复放核对 113/150 局纯 PPO。完成 105/150 局的候选否决分析，其中 34 局少烧、35 局打平、36 局多烧、0 局无候选。剩余 45 局。
- 当前最佳单次分叉为种子 19793299，通信流索引 0，第 37 步回令。575 → 394，少烧 181 格。此值属于已完成的候选分叉。
- 暂停于全量拟合和最终配对复跑之前。下一轮继续保留全部 50 种子，包括无触发的平局。数据仅报告样本内调优。

## 恢复

恢复三个原 GPT-6.1 Sol 规划工位，只允许看公开快照。移走 refinement 工位暂停标记。保留原始对照的暂停状态。运行以下命令，程序跳过已有 trial.json 的局，复用已保存的签发指令，完成剩余分叉并自动拟合和复核全 150 局。

```bash
cd /Users/xiangjutao/Desktop/brain
mv output/return_validator_refinement_20261127/sol/PLANNING_PAUSED output/return_validator_refinement_20261127/sol/PAUSE_RECORD_fixed50.txt
RETURN_GATE_PLANNER=sol OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -u -m workspace_snapshot.experiments.return_validator.refinement.fixed50
```
