# H20 本地任务分配实验报告

## 结论

本轮完成了可运行环境重建、1/3--8 机契约检查、吞吐测试、三种子 MAPPO、
H3 行为克隆热启动、类别平衡修正、开发集诊断和全新留出配对评测。

最终没有达到“3--6 机均优于 H3”的工程目标，不能宣称训练成功。冻结的最佳候选是
`bc_balanced_s4303/bc_actor.pt`，它直接从团队态势为每架无人机输出
`explore/relay/charge`，探索区域与中继人员由动态候选协议根据模型动作解析；
评估时没有 H3 接管。共同安全协议只会在返航余量不足时强制改写为充电。

该候选不建议直接替代 H3。它可作为后续训练的非塌缩初始化 checkpoint。

## 环境与复现边界

- 仓库提交：`cc6d59da9d1d0099dac171090a65a00ea4e6ac88`
- 容器：`kda-bench-evaluate-20260904`
- 硬件：8 x NVIDIA H20 96 GB；本轮训练主要使用 GPU 0--2
- Torch/CUDA：`2.9.1+cu128` / CUDA 12.8
- 驱动：535.230.02
- CPU：192 逻辑核；内存约 2 TiB
- 冻结低层 Actor SHA-256：
  `dfa5cdd0f4b673567c04220af9d82ee55f16920d55398a02471a0d535d59982e`
- 最佳候选 SHA-256：
  `7f86af2049a9ecce6f1b8a9bbd4e2c7298b08434281f97cad9ae82070efb9c7a`

历史 `experiments/feedback_attribution/joint_runtime.py` 未包含在仓库、研究快照或授权归档中。
本轮基于现有 `TaskConditionedEnv`、`GoalProtocol`、`ChargeProtocol` 和低层 Actor
重建了最小运行时。重建文件 SHA-256：
`a2987a7bb0b5f9b537c84f6c4d49f08864c41c798033e78e136c378d0c545e83`。
因此本轮结果不能声称与 2026-11-03 历史实验严格一致。

基础和扩展契约全部通过，包括：

- 1/3/4/5/6/7/8 机初始化与执行
- 可变实体掩码、空人员集合和目标去重
- 确定性回放和 600 步真实终止
- 低电量充电保护
- 重建运行时与独立物理步适配器的 UAV/火场状态一致

## 吞吐与资源

并行 smoke 同时运行时：

- 8 workers：4 局约 29.9 秒
- 16 workers：4 局约 59.2 秒
- 32 workers：4 局约 31.8 秒

仿真和进程调度是主要瓶颈，GPU 更新很轻，显存使用约 0.3 GB/训练卡。
正式首轮采用三个并行训练种子，每支 8 workers、独占一张 GPU。

## 动态调整

1. 原始 MAPPO：三个种子各训练 64 局。开发集确定性策略全部退化为 100% relay。
   相比 H3，3--6 机平均多烧约 78--172 格，站外耗尽也增加。
2. 普通 H3 行为克隆：1080 个 agent-step，监督准确率 71.6%。
   策略从全 relay 翻转为 100% explore，通信覆盖下降约 32--45 个百分点。
3. 类别平衡行为克隆：2160 个 agent-step，逆频率加权交叉熵，20 epochs。
   示范类别计数 `[1547, 480, 133]`，预测计数 `[1527, 427, 206]`，
   总准确率 81.3%。三类任务均能输出。
4. 在平衡 BC 后继续两批 MAPPO，没有得到跨规模一致改进，因此冻结 MAPPO 前的
   `bc_actor.pt` 作为本轮最佳候选。

## 全新留出结果

每种规模只有 4 个完整配对场景，均为 provisional。数值为候选减 H3；
过火和耗尽越低越好，通信覆盖差越高越好。

| UAV 数 | 候选过火 | H3 过火 | 配对过火差 | 95% bootstrap CI | 通信覆盖差 | 耗尽差 | explore/relay/charge |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 563.0 | 492.8 | +70.2 | [21.2, 134.0] | +10.2 pp | 0.0 | 56.9% / 35.3% / 7.8% |
| 4 | 496.2 | 496.5 | -0.2 | [-65.5, 41.8] | +5.1 pp | 0.0 | 63.1% / 26.7% / 10.2% |
| 5 | 467.5 | 478.0 | -10.5 | [-30.0, 9.0] | -0.3 pp | 0.0 | 75.5% / 17.5% / 7.0% |
| 6 | 483.0 | 443.5 | +39.5 | [17.2, 63.2] | +3.5 pp | 0.0 | 72.6% / 19.6% / 7.8% |
| 7 | 442.5 | 427.0 | +15.5 | [-8.0, 34.0] | -10.5 pp | 0.0 | 77.9% / 14.5% / 7.6% |
| 8 | 496.8 | 480.2 | +16.5 | [6.0, 30.8] | +7.6 pp | 0.0 | 81.1% / 12.6% / 6.2% |

3 机、6 机和 8 机结果明确不利；4/5 机样本不足以证明改善。7/8 机只作为未见规模
外推结果，不代表任意机数可用。

## 产物

- `contracts.json`：基础契约结果
- `extra_contracts.json`：运行时一致性与推理延迟
- `runtime_source_provenance.json`：运行时源码路径与哈希
- `v1_count_s4103|4104|4105/`：原始 MAPPO 三种子 checkpoint、日志和轨迹
- `bc_smoke_s4203/`：未平衡行为克隆诊断分支
- `bc_balanced_s4303/`：类别平衡 BC、MAPPO checkpoint 和日志
- `dev_*.jsonl`：开发集逐局结果
- `heldout_h3.jsonl`、`heldout_bc_balanced.jsonl`：全新留出逐局结果
- `evaluation/`：逐决策和逐物理步压缩轨迹

## 复现命令

所有命令在容器内、工作目录
`/ssd3/xiangjutao/Cerebellum-coordination-applied-to-forest-fires/workspace_snapshot`
执行：

```bash
export PYTHONPATH=$PWD/.local_allocator_deps:$PYTHONPATH
export LOCAL_ALLOCATOR_OUT=$PWD/research_outputs/local_allocator_h20_4h_20261104_1048

python3 -m experiments.local_allocator.checks
python3 -m experiments.local_allocator.extra_checks

python3 -m experiments.local_allocator.train \
  --seed 4303 --index 31 --workers 8 --batch-episodes 8 \
  --episodes 16 --seconds 1800 --device cuda:0 \
  --version bc_balanced --bc-episodes 16 --bc-epochs 20

python3 -m experiments.local_allocator.evaluate \
  --kind h3 --ns 3,4,5,6,7,8 --count 4 --start 996000 \
  --tag heldout_h3 --workers 16 --threshold 300 --relay-mode one

python3 -m experiments.local_allocator.evaluate \
  --kind mappo \
  --checkpoint "$LOCAL_ALLOCATOR_OUT/bc_balanced_s4303/bc_actor.pt" \
  --ns 3,4,5,6,7,8 --count 4 --start 996000 \
  --tag heldout_bc_balanced --workers 16
```

## 后续瓶颈

当前共享 Actor 能学到非塌缩类别分布，但跨规模泛化不稳定。下一轮应优先：

1. 扩大类别平衡示范和独立训练种子，而不是继续单纯增加当前 MAPPO 步数。
2. 在 MAPPO 中加入小权重持续 BC/动作先验约束，避免更新后破坏少数类边界。
3. 按 3/4/5/6 机分别监控任务比例和配对过火，使用更大的开发集冻结 checkpoint。
4. 最终每规模至少 30 个全新配对场景后再判断是否可替代 H3。
