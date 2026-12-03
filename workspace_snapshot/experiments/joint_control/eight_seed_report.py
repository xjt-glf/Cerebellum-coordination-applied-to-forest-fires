"""Combine the audited three-pair pilot and five-scene follow-up, without reruns."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
OLD = REPO / 'output/three_action_gate_20261117'
NEW = REPO / 'output/three_action_four_arm_20261117'
OUT = REPO / 'output/three_action_eight_seed_summary_20261118'
SEEDS = [19200003, 19200004, 19030000, 19200006, 19200007, 19200008, 19200009, 19200010]
MODES = ['rl_eval', 'h3_eval', 'reference_eval', 'policy_eval']
LABELS = dict(zip(MODES, ['RL', 'H3', 'Always LLM', 'Three-action PPO']))
COLORS = dict(zip(MODES, ['#6c7483', '#a48b3b', '#ca633a', '#137b93']))


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    old_audit = json.loads((OLD / 'replay_audit.json').read_text())
    new_audit = json.loads((NEW / 'replay_audit.json').read_text())
    assert old_audit['passed'] and new_audit['passed']
    assert old_audit['frozen_checkpoint_sha256'] == new_audit['checkpoint_sha256'] == sha(OLD / 'frozen.pt')
    followup_config = json.loads((NEW / 'preregister.json').read_text())
    assert old_audit['frozen_policy_hash'] == followup_config['policy_hash']
    for name in ['three_action.py', 'three_action_model.py']:
        assert old_audit['source_hashes'][name]['audited'] == followup_config['source_sha256'][name]
        assert sha(Path(__file__).parent / name) == followup_config['source_sha256'][name]
    records = []
    for root, cohort in [(OLD, 'previous_three'), (NEW, 'additional_five')]:
        for r in read_csv(root / 'report/comparison.csv'):
            assert int(r['seed']) in SEEDS and r['mode'] in MODES
            records.append(dict(cohort=cohort, seed=int(r['seed']), mode=r['mode'], label=LABELS[r['mode']],
                steps=600, burned_cells=int(r['burned_cells']), initial_burn=int(r['initial_burn']),
                mean_coverage=float(r['mean_coverage']), mean_exploration=float(r['mean_exploration']),
                fusion=float(r['fusion']), requests=int(r['requests']), adopted=int(r['adopted']),
                network_failures=int(r['network_failures']), timeouts=int(r['timeouts']),
                horizon_censored=int(r['horizon_censored']),
                mean_sampled_delay=float(r['mean_sampled_delay']) if r['mean_sampled_delay'] else '',
                depleted=int(r['depleted']), source=r['source']))
    assert len(records) == 26 and len({(r['seed'], r['mode']) for r in records}) == 26
    for r in records:
        assert abs(r['fusion'] - .5 * (r['mean_coverage'] + r['mean_exploration'])) < 1e-12
    wide = []
    for s in SEEDS:
        arms = {r['mode']: r for r in records if r['seed'] == s}
        assert set(arms) == (set(MODES[2:]) if s in SEEDS[:3] else set(MODES))
        p, b = arms['policy_eval'], arms['reference_eval']
        assert len({r['initial_burn'] for r in arms.values()}) == 1
        w = dict(cohort=p['cohort'], seed=s, rl_burned=arms.get('rl_eval', {}).get('burned_cells', ''),
            h3_burned=arms.get('h3_eval', {}).get('burned_cells', ''), always_burned=b['burned_cells'],
            gate_burned=p['burned_cells'], gate_minus_always=p['burned_cells'] - b['burned_cells'],
            gate_reduction_pct=100 * (b['burned_cells'] - p['burned_cells']) / b['burned_cells'])
        for k in ['mean_coverage', 'mean_exploration', 'fusion']:
            w['always_' + k] = b[k]; w['gate_' + k] = p[k]
            w[k + '_difference_pp'] = 100 * (p[k] - b[k])
        w.update(always_requests=b['requests'], gate_requests=p['requests'],
                 always_delay=b['mean_sampled_delay'], gate_delay=p['mean_sampled_delay'])
        wide.append(w)
    write_csv(OUT / 'eight_seed_total.csv', wide)
    write_csv(OUT / 'all_26_evaluations.csv', records)
    aggregates = []
    metrics = ['burned_cells', 'mean_coverage', 'mean_exploration', 'fusion', 'requests']
    for scope, seeds, modes in [('common_five_four_arms', SEEDS[3:], MODES), ('all_eight_paired', SEEDS, MODES[2:])]:
        for m in modes:
            rr = [r for r in records if r['seed'] in seeds and r['mode'] == m]
            aggregates.append(dict(scope=scope, mode=m, n_seeds=len(rr), **{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    write_csv(OUT / 'aggregate_comparisons.csv', aggregates)
    summary = dict(seeds=SEEDS, evaluated_trajectories=26, evaluated_steps=15600,
        missing_rl_h3_seeds=SEEDS[:3], frozen_checkpoint_sha256=sha(OLD / 'frozen.pt'),
        common_audited_gate_sources_verified=True,
        eight_pairs=dict(wins=sum(w['gate_minus_always'] < 0 for w in wide),
            ties=sum(w['gate_minus_always'] == 0 for w in wide), losses=sum(w['gate_minus_always'] > 0 for w in wide),
            strict_win_fraction=sum(w['gate_minus_always'] < 0 for w in wide) / 8),
        five_pairs=dict(wins=sum(w['gate_minus_always'] < 0 for w in wide[3:]),
            ties=sum(w['gate_minus_always'] == 0 for w in wide[3:]), losses=sum(w['gate_minus_always'] > 0 for w in wide[3:])),
        strict_four_arm_wins=sum(w['gate_burned'] < min(w['rl_burned'], w['h3_burned'], w['always_burned']) for w in wide[3:]),
        aggregate_means=aggregates, new_training=False, all_results_retained=True,
        verifier='accept_all_legal_successful_returns', sealed_final_test=False,
        over_80_percent_population_win_rate_established=False)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    curves = read_csv(OLD / 'report/curves.csv') + read_csv(NEW / 'report/curves.csv')
    assert len(curves) == 15600
    for r in records:
        cc = [c for c in curves if int(c['seed']) == r['seed'] and c['mode'] == r['mode']]
        assert [int(c['t']) for c in cc] == list(range(1, 601))
        assert int(cc[-1]['burned']) == r['burned_cells']
        assert abs(float(cc[-1]['mean_coverage']) - r['mean_coverage']) < 1e-10
        assert abs(float(cc[-1]['mean_exploration']) - r['mean_exploration']) < 1e-10
    write_csv(OUT / 'all_evaluation_curves.csv', curves)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axs = plt.subplots(8, 3, figsize=(14.5, 23.5))
    for ri, s in enumerate(SEEDS):
        modes = MODES[2:] if ri < 3 else MODES
        for m in modes:
            cc = [c for c in curves if int(c['seed']) == s and c['mode'] == m]
            for ax, key in zip(axs[ri], ['burned', 'mean_exploration', 'mean_coverage']):
                ax.plot([int(c['t']) for c in cc], [float(c[key]) * (1 if key == 'burned' else 100) for c in cc],
                        label=LABELS[m], color=COLORS[m], lw=2 if m == 'policy_eval' else 1.5,
                        ls='--' if m == 'reference_eval' else '-')
        for ax, title in zip(axs[ri], ['Fire-affected cells', 'Mean exploration (%)', 'Mean coverage (%)']):
            ax.set(title=f'{s} | {title}', xlabel='Simulation step', xlim=(0,600)); ax.grid(alpha=.18)
        axs[ri,1].set_ylim(0,100); axs[ri,2].set_ylim(0,102)
    handles, labels = axs[3,0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', bbox_to_anchor=(.5,.982), frameon=False)
    fig.suptitle('Eight scenes | Same frozen PPO gate\nFirst three rows: paired pilot; last five: four-arm follow-up', fontsize=14, y=.997)
    fig.tight_layout(rect=(0,0,1,.968)); fig.savefig(OUT/'eight_scene_lines.png',dpi=160); fig.savefig(OUT/'eight_scene_lines.pdf'); plt.close(fig)
    # Every line in this figure averages the same eight paired scenes.
    fig, axs = plt.subplots(1,3,figsize=(14,4.2))
    for m in MODES[2:]:
        for ax,key in zip(axs,['burned','mean_exploration','mean_coverage']):
            yy = np.array([[float(c[key]) for c in curves if int(c['seed']) == s and c['mode'] == m] for s in SEEDS])
            ax.plot(range(1,601), yy.mean(0)*(1 if key=='burned' else 100), label=LABELS[m], color=COLORS[m], lw=2,
                    ls='--' if m=='reference_eval' else '-')
    for ax,title in zip(axs,['Fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
        ax.set(title=title,xlabel='Simulation step',xlim=(0,600)); ax.grid(alpha=.18)
    axs[1].set_ylim(0,100); axs[2].set_ylim(0,102)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.9)); fig.savefig(OUT/'eight_pair_mean_lines.png',dpi=180); fig.savefig(OUT/'eight_pair_mean_lines.pdf'); plt.close(fig)
    table = '\n'.join(f"| {'上次' if i<3 else '本次'} | {w['seed']} | {w['rl_burned'] if i>=3 else '—'} | {w['h3_burned'] if i>=3 else '—'} | {w['always_burned']} | {w['gate_burned']} | {w['gate_minus_always']:+d} |" for i,w in enumerate(wide))
    detail = '\n'.join(f"| {w['seed']} | {w['always_mean_coverage']:.2%} / {w['gate_mean_coverage']:.2%} | {w['always_mean_exploration']:.2%} / {w['gate_mean_exploration']:.2%} | {w['always_fusion']:.2%} / {w['gate_fusion']:.2%} | {w['always_requests']} / {w['gate_requests']} | {w['always_delay']:.2f} / {w['gate_delay']:.2f} |" for w in wide)
    means = '\n'.join(f"| {'本次共同五组' if a['scope'].startswith('common') else '全部八组配对'} | {LABELS[a['mode']]} | {a['n_seeds']} | {a['burned_cells']:.3f} | {a['mean_coverage']:.2%} | {a['mean_exploration']:.2%} | {a['fusion']:.2%} | {a['requests']:.3f} |" for a in aggregates)
    (OUT/'README.md').write_text(f'''# 三动作 PPO 门控：上次三组 + 本次五组总表

整理日期：2026-11-18。八个种子全部保留。每条轨迹均为 600 个物理步；这里只统计评估，共 26 条轨迹、15,600 步，不混入训练样本。

## 过火格子总表

越低越好。差值 = 门控 − 持续调用，负数表示门控胜出。

| 批次 | 种子 | RL | H3 | 持续调用 | 三动作 PPO 门控 | 差值 |
|---|---:|---:|---:|---:|---:|---:|
{table}

“—”表示上次三组在本轮同口径评估中没有 RL/H3 轨迹；没有用别的环境版本结果填补，也没有补跑这些缺失项。

## 覆盖、探索、融合、调用与延迟

以下每个配对单元格均按“持续调用 / 门控”排列。融合 = 0.5 × 平均覆盖率 + 0.5 × 平均探索率。延迟为该轨迹所有已发起请求的实际抽样延迟均值，单位为物理步；包含失败与终止时尚未返回的请求，不能等同于成功指令的执行等待均值。失败、超时和终止截断分别列在完整数据中。

| 种子 | 平均覆盖率 | 平均探索率 | 融合指标 | 请求次数 | 抽样延迟均值 |
|---|---:|---:|---:|---:|---:|
{detail}

## 在共同种子集合上比较均值

| 范围 | 策略 | 种子数 | 过火格子 | 覆盖率 | 探索率 | 融合 | 调用次数 |
|---|---|---:|---:|---:|---:|---:|---:|
{means}

八组配对共 **{summary['eight_pairs']['wins']} 胜、{summary['eight_pairs']['ties']} 平、{summary['eight_pairs']['losses']} 负**，严格胜率 **{summary['eight_pairs']['strict_win_fraction']:.1%}**；本次五组为 {summary['five_pairs']['wins']} 胜、{summary['five_pairs']['ties']} 平、{summary['five_pairs']['losses']} 负。本次门控在 {summary['strict_four_arm_wins']}/5 个种子中严格低于另外三组全部对照。平局不计入胜场。

本次五组门控与持续调用的平均过火格子恰好相同；单个种子的胜负不能代替总体收益。八组平均过火差异很小，需要同时看覆盖与探索代价。本轮结果不足以支持“超过 80% 种子胜出”，也不支持“全面优于持续调用”。不筛除失败种子，不将后验成功子集作为无偏结论。

## 可比性与核验

- 两批使用同一个冻结 checkpoint `output/three_action_gate_20261117/frozen.pt`；SHA256：`{summary['frozen_checkpoint_sha256']}`。本次五组无训练、无优化器更新。
- 当前方法为三动作 L/QH/QR 门控，验证器统一采纳合法、成功返回的指令，**不是学习型门控加拒绝验证器的结果**。门控在决策周期边界选择，而不是每物理步抢占已有周期。
- 两个大模型组均由同一助手基于各自请求时的公开快照提供完整无人机/人员计划，运行统一的可变延迟模型与执行协议。不同请求时刻会遇到不同延迟/失败样本；指令及状态分叉后并不相同。这是完整闭环系统对比，不能将差值都归因于门控网络。
- 纯 RL/H3 只分配任务标签，经共同目标解析器和冻结低层 actor 执行；人员使用自己的地图自主移动。高层公开信息约束不等于已经重新审核并改写全部历史低层 actor 特征。
- 上次三组包含旧失败种子回测 19030000；其余为开发种子。每个种子仅一次有固定随机种子的策略采样，未进行封存测试、多次独立重复或统计显著性检验。
- 上次审计核验 22 条轨迹（含 16 条训练、6 条评估），本次审计核验 20 条评估轨迹。合并只取其中 26 条评估；总表逐项核对终点、平均指标、600 步完整性、共同初始过火数量和 checkpoint 哈希，不重跑实验或重写原始记录。
- 两个原始审计文件：`../three_action_gate_20261117/replay_audit.json`、`../three_action_four_arm_20261117/replay_audit.json`。各原目录保留公开输入、人工指令、请求记录和逐步环境轨迹。

## 文件

- [八组总表 CSV](eight_seed_total.csv)：配对过火、覆盖、探索、融合、请求和延迟。
- [全部 26 条评估 CSV](all_26_evaluations.csv)：四组完整指标、请求失败分类及原始路径。
- [共同种子均值 CSV](aggregate_comparisons.csv)：四组共同五种子、两组共同八种子分开计算。
- [八组折线图 PNG](eight_scene_lines.png) / [PDF](eight_scene_lines.pdf)：八行三列；上次三行仅绘制已有的两组，缺失数据不画成零。
- [八组配对均值折线图 PNG](eight_pair_mean_lines.png) / [PDF](eight_pair_mean_lines.pdf)：仅对同一八组的两个完整策略求均值。
- [全部逐步曲线 CSV](all_evaluation_curves.csv)、[机器可读结论](summary.json)、[来源哈希](source_manifest.json)。

复现汇总：`.venv/bin/python -m workspace_snapshot.experiments.joint_control.eight_seed_report`。
''')
    sources = [OLD/'frozen.pt', OLD/'replay_audit.json', NEW/'replay_audit.json',
               OLD/'report/comparison.csv', NEW/'report/comparison.csv', OLD/'report/curves.csv', NEW/'report/curves.csv']
    (OUT/'source_manifest.json').write_text(json.dumps({str(p.relative_to(REPO)):sha(p) for p in sources},indent=2)+'\n')
    files = [p for p in OUT.iterdir() if p.is_file() and p.name != 'artifact_hashes.json'] + [Path(__file__)]
    (OUT/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(REPO)):sha(p) for p in files},indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
