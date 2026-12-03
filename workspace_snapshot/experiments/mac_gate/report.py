"""Render the completed local experiment from saved physical-step measurements."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .runtime import ROOT


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    assert read(ROOT / 'status.json')['phase'] == 'complete'
    audit = read(ROOT / 'audit.json')
    assert audit['status'] == 'passed'
    all_metrics = lines(ROOT / 'private/metrics.jsonl')
    metrics = {m['kind']:m for m in all_metrics if m['kind'] != 'train'}
    kinds = ['R', 'H', 'A', 'B', 'gate']
    labels = {'R':'Fast RL', 'H':'H3', 'A':'Always LLM / old-plan wait',
              'B':'Always LLM / RL wait', 'gate':'PPO gate (3 updates)'}
    colors = dict(zip(kinds, ['#2867A1', '#77843D', '#C18A22', '#D46937', '#AB4F83']))
    styles = dict(zip(kinds, ['-', (0,(5,2)), (0,(2,2)), (0,(7,2,1,2)), '-.']))
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
        'axes.titlesize':13, 'axes.labelsize':11, 'axes.spines.top':False,
        'axes.spines.right':False, 'axes.edgecolor':'#6B7280', 'text.color':'#182636',
        'axes.labelcolor':'#182636', 'xtick.color':'#445161', 'ytick.color':'#445161',
        'grid.color':'#E5E9EE', 'grid.linewidth':.6, 'lines.linewidth':1.8})
    fig, axs = plt.subplots(2,2,figsize=(13.4,8.5))
    for k in kinds:
        m = metrics[k]
        steps = read(ROOT / 'private' / m['key'] / 'eval_steps.json')
        t = np.array([s['t'] for s in steps])
        explored = np.array([s['exploration'] for s in steps])
        coverage = np.array([s['coverage'] for s in steps])
        running_e = explored.cumsum()/t
        running_c = coverage.cumsum()/t
        assert np.isclose(running_e[-1], m['mean_exploration'])
        assert np.isclose(running_c[-1], m['cov_mean'])
        series = [[s['burned'] for s in steps], running_e*100, running_c*100, (running_e+running_c)*50]
        for ax, y in zip(axs.flat, series):
            ax.plot(t, y, label=labels[k], color=colors[k], linestyle=styles[k])
    titles = ['(a) Cumulative fire-affected cells', '(b) Time-average exploration',
              '(c) Time-average personnel coverage', '(d) Fusion: 0.5 coverage + 0.5 exploration']
    for i, (ax, title) in enumerate(zip(axs.flat, titles)):
        ax.set_title(title, loc='left', pad=11)
        ax.set_xlim(1,600); ax.set_xticks([1,100,200,300,400,500,600])
        ax.set_xlabel('Simulation step'); ax.grid(axis='both'); ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylim(0,700); ax.set_ylabel('Cells (lower is better)')
        else:
            ax.set_ylim(0,100); ax.set_yticks([0,25,50,75,100]); ax.set_ylabel('% (higher is better)')
    fig.suptitle('Mac online PPO pilot: frozen-policy comparison', x=.07, y=.98, ha='left', fontsize=18, fontweight='bold')
    fig.text(.07,.938,'One held-out scene (seed 19005000) · 600 steps per arm · synthetic variable latency', fontsize=11)
    handles, names = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5,.915), ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.07,right=.98,bottom=.11,top=.80,hspace=.40,wspace=.24)
    fig.text(.07,.035,'Each rate is the mean over steps 1…t. Final endpoints match the result table. No confidence intervals: one test scene.', fontsize=10, color='#526071')
    fig.savefig(ROOT / 'evaluation_curves.png', dpi=180)
    plt.close(fig)
    fields = ['kind','seed','burned_cells','mean_exploration','cov_mean','fusion','total_reward','requests','accepted','depleted']
    summary = [{f:metrics[k][f] for f in fields} for k in kinds]
    (ROOT/'evaluation_summary.json').write_text(json.dumps(summary, indent=2))
    table = '\n'.join(f"| {labels[k]} | {metrics[k]['burned_cells']} | {100*metrics[k]['mean_exploration']:.2f}% | {100*metrics[k]['cov_mean']:.2f}% | {100*metrics[k]['fusion']:.2f}% | {metrics[k]['total_reward']:.4f} | {metrics[k]['requests']} |" for k in kinds)
    prob = audit['frozen_gate_probability_on_heldout_states']['final']
    updates = lines(ROOT/'training_updates.jsonl')
    train_table = '\n'.join(f"| {m['index']+1} | {m['seed']} | {m['decisions']} | {m['requests']} | {m['total_reward']:.6f} |" for m in sorted(all_metrics,key=lambda a:a['index']) if m['kind']=='train')
    replay_seconds = [r['replay_seconds'] for r in audit['episodes']]
    text = f'''# 这台 Mac 能训练小型门控，但本轮尚未学出稳定优势

2026-11-07。本轮已在 Apple M2 / 16 GB Mac 上完成真实在线 PPO：3 个完整训练回合、1800 个物理步、69 次门控决策、38 次由会话中的 Codex 根据当时公开观测亲自生成的完整计划、3 次 PPO 更新（12 个优化器步骤）。随后冻结最终模型，跑完一个全新场景中的五组对照。训练和评估合计 4800 个物理步、88 个真实请求响应。

这是可训练性试验，尚未得到可部署的门控。测试状态上的最终请求概率为 {100*prob['min']:.3f}%–{100*prob['max']:.3f}%，平均 {100*prob['mean']:.3f}%，仍接近随机二选一。不能把一次场景的好坏归因于门控已经学会了何时调用大模型。

## 五组对照的实际结果

各组使用同一测试种子 19005000、相同修订环境、冻结低层控制器和任务分配 RL、相同 600 步时域、相同延迟生成机制和返回采纳规则。A/B/gate 共 50 个评估请求，所有计划均由本会话助理读取请求时刻的公开快照后明确编写。没有使用私有未来延迟或真实火场地图生成计划。

| 方法 | 最终过火格子 ↓ | 平均探索率 ↑ | 平均覆盖率 ↑ | 融合指标 ↑ | 总训练目标 ↑ | 请求数 ↓ |
|---|---:|---:|---:|---:|---:|---:|
{table}

![五组折线对照](evaluation_curves.png)

平均探索率是 600 个物理步的探索率均值，不是最后一步的探索率。覆盖率包括基地和有效无人机通信覆盖。融合指标严格为 0.5 × 平均覆盖率 + 0.5 × 平均探索率。过火格子沿用环境定义，包含正在燃烧、燃尽和已扑灭的曾过火格子。初始过火格子为 291。

本场景中，门控比纯 RL 少过火 28 格，但平均探索率低 9.07 个百分点，融合指标低 4.11 个百分点，总目标低约 0.0261。门控使用 13 次请求，A 为 18 次，B 为 19 次；不能单凭减少请求就宣称更好。大模型组较小的过火面积也没有自动转换为最好的综合收益。没有检验统计显著性，没有选取最好种子，也没有用测试表现选 checkpoint。

## 算力与训练真实性

机器为 Apple M2、8 核 CPU、10 核 GPU、16 GB 统一内存；PyTorch 2.15.0 的 MPS 可用。这里训练的是 61,699 参数的门控，不是训练大模型或重训低层 actor。小网络 50 次更新的预检耗时：CPU 0.01955 秒、MPS 0.02221 秒，因此本轮用 CPU，避免小批次的设备调度开销。该微基准不能外推到大型网络。

完整回放中每个 600 步回合耗时约 {min(replay_seconds):.1f}–{max(replay_seconds):.1f} 秒，包含环境、冻结策略推理、日志比对及训练回合的 PPO 更新。主试验日志里的 seconds 含人工计划等待，不能当成仿真速度。

门控网络为 415 → 128 Tanh → 64 Tanh，共享编码器后接二分类 actor 与标量 critic。输入为当时公开状态：任务与目标、各无人机位置/电量/返航余量、人员最后送达的位置和消息年龄、任务进展、局部知识图摘要、RL 候选动作、请求历史与延迟预测。未来真实延迟、隐藏服务队列与火场真值不进入门控输入。

动作 L 执行 20 步 RL；QR 在请求时冻结快照，等待模拟 D 步后采纳合法计划并执行 20 步。等待中 RL 每 20 步刷新；A 组则在任务仍有效时沿用旧计划，无效/首轮处使用 RL。超时阈值 40 步，恰好 40 步可返回；到达 600 步终点优先于采纳。失败或超时后回到 RL。人员指令不会因为无人机切换到 RL 被无条件取消，但仍遵守断联、到期与完成规则。

这轮是按决策周期采样的半马尔可夫门控，尚未实现原始目标中的“每一步均可重新决定是否请求”，也没有 GRU、学习型返回采纳或 H3 动作分支。它验证最小在线训练链路，不能冒充完整最终方案。

每个物理步奖励：

`r_t = 0.5*(coverage_t + exploration_t)/600 - 0.5*delta_burn_t/500 - new_depleted_t - 0.1*long_disconnect_fraction_t/600`

每次 QR 额外扣 0.001。累计回报等于融合指标减新增过火惩罚、耗尽惩罚、长断联惩罚和请求成本。策略折扣 gamma=1，GAE 按物理持续时间使用 0.997^duration；每个完整回合形成一个 on-policy batch，PPO 4 epochs、学习率 3e-4、clip 0.2、熵系数 0.02、value 系数 0.5、梯度裁剪 0.5。无历史 68 条动作标签参与，无启发式伪装成大模型回复。

| PPO 更新 | 训练种子 | 决策数 | 大模型请求 | 回合目标 |
|---|---:|---:|---:|---:|
{train_table}

三个回合使用不同种子，其回报不能直接解释成收敛曲线。最终模型使用最后一次更新，不按测试结果挑选。训练中的末尾无收益请求照常付费，未事后删除。

## 延迟模型与信息边界

当前采用可解释的合成机制，并未拟合真实通信时延。固定信号站 (0,50)，选 120 格范围内距离最近且仍有电的无人机作为网关。距离、网络拥塞、服务队列和随机抖动共同产生实际延迟；网络公告每 10 步更新，隐藏服务队列使用固定先验预测。提供均值、p50、p90、超时概率和失败概率作为输入；实际返回时刻仅调度器可见。

88 个请求实际延迟为 {audit['delay']['min']}–{audit['delay']['max']} 步，均值 {audit['delay']['mean']:.2f} 步；事件统计为 `{json.dumps(audit['request_statuses'],ensure_ascii=False)}`。没有超时样本不等于实现不支持超时，40/41 步边界另有单元测试。各组共享同一种子下的外生网络/服务状态序列，发送时间和网关位置不同会产生不同实际延迟。没有建模请求途中网关掉电及多请求服务排队的交互。

人员私有地图、距离严格小于 10 格融合、无人机间无限距共享、人员在覆盖内交换地图、无已知火且无指令时不自行动作等协议继续保留。LLM 可以在没有已知火时主动调动人员。此次在隔离运行目录修复人员 0/99 边界不可达及同一取整格内的连续移动问题；所有基线均重跑，不能直接拼接旧环境结果。

需要保留的限制：旧的冻结低层 actor 仍包含真值派生特征（例如 burned_area_rate 等），因此整个系统还不能宣称严格部分可观测信息公平。门控/规划器的直接输入采用公开接口并做了反泄漏测试，但这不能替代对所有旧低层特征的全面清理。代码实现者和人工规划者为同一会话助理，多组请求也由同一助理处理，不构成独立双盲评测。

## 验证与可复现产物

6 个新增测试、7 个冻结协议测试通过，覆盖完整 600 步分叉回放、私有真值与未来延迟不改变公开状态、人员任务保持、坐标边界、延迟边界与 PPO 参数更新。本轮另从零完整回放了 8 个实际试验回合：公开快照、门控转移、600 步指标、奖励、人员事件、私有请求时序逐项完全一致，3 次 PPO 更新重新计算后 checkpoint 哈希也完全一致。

初始到最终的 actor 参数有 {audit['parameter_delta']['actor']['changed']} 个发生改变，L2 差值 {audit['parameter_delta']['actor']['l2']:.8f}；编码器与 critic 也均有变化。因此不是只有保存权重或拟合历史标签。详细数值见 [audit.json](audit.json) 和 [training_updates.jsonl](training_updates.jsonl)。

- [最终 checkpoint](gate_last.pt)、[初始 checkpoint](gate_initial.pt)、[运行配置](config.json)
- [公开请求](public_prompts.jsonl)、[人工响应](responses.jsonl)、[运行状态](status.json)
- [汇总数据](evaluation_summary.json)、[硬件预检](hardware_benchmark.json)、[依赖版本](requirements-lock.txt)
- [源码与运行说明](../../workspace_snapshot/experiments/mac_gate/README.md)

`private/` 中包含评估真值、未来延迟及完整驱动器快照，只供审计，不能送给规划器。`preflight_alias_fix/` 是训练前调试存档，不计入 88 个主试验请求。冻结源与运行时的文件哈希保存在 `runtime/manifest.json`；新增代码哈希在 `source_manifest.json`。

## 后续训练的实际约束

本机计算能力足以继续小型门控训练，瓶颈是在线大模型计划的供给和样本效率。当前模式需要会话助理逐条读取实际快照并写回复，训练脚本本身不会自动调用这个聊天会话，因此不能把此模式描述为离开会话后还能无人值守的大规模训练。

进一步训练应保留这份试验不动，在新运行目录增加训练场景和回合、加入未训练随机门控对照、固定独立验证集后调参，并以多个新测试种子验证收益。若要数百/数千回合连续训练，需要可程序调用的规划服务或单独运行的本地大模型；本轮没有验证本机本地大模型的质量与吞吐。只允许精确同状态复用原答复，不能把近似检索或启发式生成冒充真实大模型回复。若使用蒸馏规划器训练，需单独标注代理实验并在真实规划器上重新评估。
'''
    (ROOT/'report.md').write_text(text)
    schema = dict(dimension=415, normalization='fixed divisions and final clip to [-3,3]; see model.features',
        blocks=[dict(name='global/history/delay',start=0,end=25), dict(name='four UAVs and RL candidates',start=25,end=105),
                dict(name='ten personnel public telemetry and missions',start=105,end=265),
                dict(name='25 exploration tiles',start=265,end=365), dict(name='25 known fire tiles, two channels',start=365,end=415)])
    (ROOT/'feature_schema.json').write_text(json.dumps(schema, indent=2))
    module = Path(__file__).parent
    manifest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(module.glob('*')) if p.is_file()}
    (ROOT/'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(figure=str(ROOT/'evaluation_curves.png'), report=str(ROOT/'report.md'), summary=summary),indent=2))


if __name__ == '__main__':
    main()
