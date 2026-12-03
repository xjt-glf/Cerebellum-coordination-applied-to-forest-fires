# 延迟回包指令验证器，2026-11-10

独立模块；冻结现有 541 维 PPO 请求门控、低层 actor、环境和延迟机制。验证器只在成功回包后输出整份计划的采纳或拒绝。拒绝执行 RL 20 步，保留有效人员任务；不立即重请求，不凭私有信息修改计划。超时/失败仍由公共执行协议处理。

## 输入和网络

输入 1933 维：请求时公开状态 541、返回时公开状态 541、二者差分 541、结构化 UAV/人员计划及当前可见几何关系 302、实际等待时长与预测误差等 8 维。返回时公开观测通过无副作用副本读取，不改变请求门控的反馈缓存。旧指令、当前已交付遥测和真实已发生时长可用；真实火场、失联人员真实位置、未来网络状态不可用。指令 review 文本不编码。

三个时间状态使用共享 541→128→64 编码器，计划用 302→64 编码器；拼接后 264→96→64，输出 actor(2)、critic(1)、辅助分叉 Q(2)。Actor 的采纳概率是策略概率，尚未校准为“指令正确概率”。

## 强化学习

16 个新训练种子，每两条完整 600 步轨迹做一批 PPO；请求门控始终冻结、确定性执行。验证器从约 80% 采纳率开始随机探索，不使用人工采纳标签。

每物理步奖励：

`-新增过火格子/100 + 0.1*(覆盖率+探索率)/600 - 新耗尽无人机数 - 0.1*长期失联人员比例/600`

从采纳/拒绝发生时刻累计到下一次验证决策，最后一次累计到终止；等待已经发生的代价和已付请求费用不重复记到当前验证动作。gamma=1，GAE lambda 按物理持续时间为 0.997**duration。

每个训练回包状态完整分叉采纳/拒绝，各运行相同的最多 80 个物理步：前 20 步执行所选方案，之后均使用 RL，并遵守人员任务持久化。这些环境收益用于辅助 Q 学习及期望收益策略梯度；PPO 主优势来自实际完整轨迹。不是模仿 Codex 的采纳标签，也不是将分叉真值输入网络。有限时域 RL 后续不等于最优未来，不当成长期 oracle。

PPO lr=3e-4、clip=.15、前 3 批最多 8 epochs；训练日志显示 KL 很小、状态区分不足，后续批改为最多 48 epochs，并将 KL 提前停止阈值从 .08 收紧为 .02（尚未运行留出评估）、熵=.02、价值损失=.5；辅助 Q 损失=.2、分叉策略梯度=.5。每批采样前冻结策略，用日志概率与权重哈希验证 on-policy。

## 预注册比较

训练 19020000–19020015；验证 19021000–19021001；最终测试 19022000–19022002。最终训练权重在验证前冻结；不根据测试结果挑权重。对照为原 PPO 请求门控的成功回包全部采纳，实验组为同一 PPO 加验证器；两组都由本会话助理根据不可刷新的请求时公开快照亲自规划 UAV 和人员，完整保存请求与回复。新对照重跑，不能把更新后的助理规划与旧论文表直接比较。

主指标最终累计过火格子；同时报告完整时间平均探索率、覆盖率、融合、请求数、拒绝数、耗尽和真实等待。保留所有结果，包括无改善或退化；不得只保留成功种子。

## 执行

使用项目已有 `.venv/bin/python`。入口 `python -m workspace_snapshot.experiments.command_validator.runner --start`；`--show` 只展示公开请求。助理编写 `{ticket: plan}` 文件，再用 `--answers 文件` 继续。没有明确回复就等待，绝不自动编造大模型输出。

输出在 `output/command_validator_20261110/`，包含配置、权重、真实更新日志、公开请求/回复、私有逐步奖励和分叉回报。已冻结历史数据不修改。当前仍受低层特权输入、合成延迟、小规模单次训练、动作相关随机消耗及非盲化会话规划者的限制。

## 本轮训练监督记录

16 条 600 步轨迹完成后，得到 120 次有效回包决策、240 条辅助分叉和 203 次 PPO 优化器更新。最终权重在训练状态上会拒绝 9 次，但这些拒绝的 80 步分叉过火合计比全采纳多 7 格，故不能据此声称有效。

随后尝试 `refine.py`：只用已有双动作环境回报优化期望收益，加入相对 PPO 策略的 KL 约束；前 12 个原训练场景拟合，后 4 个原训练场景用于控制这次优化。它不是人工动作标签模仿；该内部划分也不构成独立验证，因为 PPO 初始化已使用全部训练场景。400 次候选优化均未改善预定内部标准，`selected_epoch=0`，因此最终仍保留原 PPO 权重。全部尝试保存在 `refinement.json`，新 validation/test 不参与这一选择。

最终比较须查看输出目录的 `analysis/report.md`，不能把训练分叉指标替代完整闭环评估。最终模型的采纳概率仍不是经过概率校准的“正确性置信度”。

## 已完成的闭环结果

两场验证完全打平。三个预先固定的新测试种子的累计过火：原 PPO 全采纳对照为 501 / 727 / 476，增加验证器为 499 / 508 / 457；平均 568→488（减少 14.08%）。同一批测试的平均探索率 55.03%→60.35%，平均覆盖率 89.03%→88.47%，融合 72.03%→74.41%。验证器拒绝 19 次有效回包中的 3 次；另一次请求因到达仿真终点而未返回。

这是小样本正结果，保留为候选版本，尚未替换默认线上策略。第二个种子贡献总过火减少的 91.25%；第一个种子平均覆盖下降 17.02 个百分点。拒绝时延为 8 / 9 / 8 步，因此不能把结果直接宣称为已证明延迟适应能力。训练的实际到达时延覆盖 6–32 步，来源于合成网络模型。

4 项新增检查通过；26 条完整主轨迹指标、181 次验证决策和 240 条训练分叉通过来源及数值审计。6 条测试轨迹从归档公开回复重放，完整 600 步指标序列及验证动作完全一致。原 PPO 门控哈希未改变。重放检查不重新调用大模型，也不重新训练。

复现输出与审计：

```bash
.venv/bin/python -m unittest workspace_snapshot.experiments.command_validator.test_validator -v
.venv/bin/python -m workspace_snapshot.experiments.command_validator.audit --replay-test
.venv/bin/python -m workspace_snapshot.experiments.command_validator.report
```

冻结权重：`output/command_validator_20261110/validator_frozen.pt`。报告与 PNG/PDF/SVG 折线图：`output/command_validator_20261110/analysis/`。其中 `manifest.json` 保存源代码、模型和数据哈希，`test_validator_decisions.json` 保存每次测试采纳/拒绝及概率。

## 独立推断接口示例

```python
import torch
from workspace_snapshot.experiments.command_validator.model import Validator, encode

ck = torch.load("output/command_validator_20261110/validator_frozen.pt",
                map_location="cpu", weights_only=False)
model = Validator()
model.load_state_dict(ck["model"])
model.eval()
# 两个 frame 必须遵循本实验公开观测协议；elapsed 是已发生的仿真等待步数。
x = encode(request_frame, arrival_frame, delayed_plan, elapsed)
with torch.no_grad():
    logits, value, branch_q = model(torch.from_numpy(x)[None])
    accept = bool(logits.argmax(-1).item())
    policy_probability = logits.softmax(-1)[0, 1].item()
```

只在成功回包且尚有执行时间时调用。拒绝沿用运行时 RL 候选并保留有效人员任务，不将旧人员任务一并清空；接受整份延迟计划。失败/超时按原公共协议处理。`policy_probability` 不是经过校准的正确性概率。

## 2026-11-11：故障诊断与动作价值候选

原五场追加测试中，助理验证器第一场多烧 29 格。`diagnose.py` 对到达 t=186 的共同状态做执行审计和分组件干预：整份拒绝丢失西北中继，通信先退化、过火随后增加。历史闭环与固定 RL 后续分叉分别报告，不能混用终点数值。旧 PPO 有真实更新，但短分叉火损信号稀疏；旧编码遗漏航点坐标。explore/patrol 合并是用户确认的已有取舍，本轮保持，不改低层巡火执行。

`value_model.py` 是独立候选：公开请求/到达状态、真实等待时长、实际命令语义、人员航点及几何覆盖代理，经共享 UAV/人员编码器与三成员动作价值网络，估计采纳相对 RL 的收益。几何代理不调用未来环境。模型学习环境分叉回报，不使用助理采纳标签，也不是新的在线 PPO。

`collect_revision.py` 从原 16 条训练轨迹复用已明确编写的计划，在原实际等待及实际模拟 5/30 步等待后，分别采纳/拒绝 20 步，再共同使用 RL 到终点。原 80 步分叉及完整历史轨迹逐项复核。12 个场景用于拟合、4 个场景用于开发选择；新测试种子预先固定为 19024003、19024017、19024041。

```bash
.venv/bin/python -m unittest workspace_snapshot.experiments.command_validator.test_value_model -v
.venv/bin/python -m workspace_snapshot.experiments.command_validator.collect_revision --workers 4
.venv/bin/python -m workspace_snapshot.experiments.command_validator.train_value --wait
.venv/bin/python -m workspace_snapshot.experiments.command_validator.train_compact
.venv/bin/python -m workspace_snapshot.experiments.command_validator.evaluate_value --start
# 按 --show 显示的公开请求编写真实计划，再用 --answers 文件继续；不自动伪造大模型。
.venv/bin/python -m workspace_snapshot.experiments.command_validator.evaluate_value --replay
.venv/bin/python -m workspace_snapshot.experiments.command_validator.report_revision
```

输出目录为 `output/command_validator_revision_20261111/`。旧门控、旧验证器、低层 actor、环境和线上默认配置不变。训练脚本拒绝静默覆盖冻结权重；重复启动评测也会被拒绝。是否采用新候选须以新场景闭环结果为准，不能以拒绝次数更多或训练损失下降为准。

实际训练后，首版多层价值网络出现过拟合，没有用于新测试。最终评测入口使用 `compact_value.py` 的三成员正则化线性动作价值网络及 `compact_value_verifier_frozen.pt`。77 个公开几何交互特征的权重由成对环境回报拟合；开发选择采用 80/160 步目标、正则系数 3、拒绝门槛 0.25、分歧系数 0.5。`compact_training_report.json` 明确保留开发集整体相关性仍弱的限制。

**最终结论：本轮候选不通过，不替换原 PPO 验证器。** 三个新种子全采纳/原验证器/新候选的平均过火为 521.33/492.33/521.33。完整 9 条轨迹的 5400 步与 69 次请求重放一致。`posthoc_revision.py` 仅做测试后诊断，没有再次拟合：新模型有价值预测方向错误；固定 RL 后续也出现与真实 PPO+大模型闭环相反的长期收益排序。下一轮须修正后续策略匹配和独立场景泛化，不能复用这三场作为调参后的新测试。
