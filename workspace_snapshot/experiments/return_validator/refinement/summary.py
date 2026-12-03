"""Build a compact, reproducible report of the paired small screens."""
import csv

from .runtime import ROOT, read


def render():
    wide = []
    case_rows = []
    lines = [
        '# 自然延迟复盘与校验器小规模训练',
        '',
        '主指标是第 600 步的累计过火格数。下表差值均为加校验器减去冻结 PPO 门控，负数表示加校验器少烧。每个格子为该档配对均差。胜、平、负按种子和档位配对，在同一配对内先平均随机流。',
        '',
        '## 旧自然延迟结果',
        '',
        '原 50 个种子每种 3 条随机流。冻结 PPO 平均 517.30 格，加旧校验器 519.25 格，配对差 +1.95 格，按种子重采样的 95% 区间为 [−8.75, +13.15]。旧校验器拒绝 788/1306 条送达指令。种子 19791761 的第一条早期回令是最大回退的主要原因。单独恢复采纳就从 770 格降至 503 格。[配对分叉诊断](diagnosis/natural.md)',
        '',
        '## 重训与回归测试',
        '',
        '规划由 GPT-6.1 Sol 读取请求时的公开快照下令。各组对相同快照复用同一份原始指令。校验器在送达时读取实际延迟、公开观测和指令。新策略每局最多拒绝一次。训练标签由同一状态下全部采纳与仅拒绝一次的两条 600 步轨迹给出。过火真值仅用于事后评价和训练回报。',
        '',
        '| 小测 | 版本 | 自然 | 0–9 | 10–19 | 20–29 | 30–39 | 40–50 | 胜 / 平 / 负 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for panel in ('pilot', 'independent_v4', 'independent_v5', 'independent_v6', 'v6_regression', 'independent_v7', 'v7_regression', 'independent_v8', 'confirmation'):
        for file in sorted((ROOT / panel).glob('*.json'), key=lambda f: f.stat().st_mtime):
            rec = read(file)
            if not isinstance(rec, dict) or rec.get('stage') != panel or 'profiles' not in rec:
                continue
            totals = [sum(g[k] for g in rec['profiles']) for k in ('win', 'tie', 'loss')]
            means = [f"{g['delta']:+.2f}" for g in rec['profiles']]
            lines.append('| ' + ' | '.join([{'pilot':'回归','independent_v4':'第四版独立校准','independent_v5':'第五版独立校准','independent_v6':'第六版独立校准','v6_regression':'旧校准场景回归','independent_v7':'第七版独立校准','v7_regression':'第七版旧校准回归','independent_v8':'第八版独立校准','confirmation':'独立确认'}[panel],
                rec['version'], *means, ' / '.join(map(str,totals))]) + ' |')
            for g in rec['profiles']:
                wide.append(dict(panel=panel, version=rec['version'], **g))
            case_rows.extend(dict(panel=panel, version=rec['version'], **d) for d in rec['details'])
    lines += [
        '', '四种子回归每种一条随机流，各版本复用这四个种子，仅作为迭代依据。初期预登记要求在进入独立确认前，回归面板各配对须无过火退步，且至少两个不同世界获得严格改善。有校准集的模型还需通过其单独的校准门槛。独立确认另取四个种子，每种两条流。原 50 种子已作回溯分析，与新种子的结论分开。',
        '', '[逐种子差值](small_seed_results.csv) · [各档完整均值和次指标](small_profile_results.csv) · [预登记](small_protocol.json)',
    ]
    regime = read(ROOT/'models/latency_protected_v3.json')
    if regime.get('calibration_state')=='completed':
        c=regime['calibration']
        lines.extend(['','## 第三版独立校准','',
            f"在另 {c['worlds']} 个种子、{c['episodes']} 个条件中，采纳路径上发生 {c['vetoed']} 次拒绝，{c['helped']} 胜、{c['episodes']-c['helped']-c['harmed']} 平、{c['harmed']} 负。每次实际拒绝的单次分叉均运行到第 600 步。通过要求是无退步并至少改善两个种子。本次未达到改善要求。"])
    observed=ROOT/'future_training'/'18327309_3'/'returns.json'
    if observed.exists():
        rows=read(observed)
        datum=next((z for z in rows if z['arrival']==31),None)
        if datum is not None:
            lines.extend(['','## 同状态、不同后续时延','',
                f"训练种子 18327309 在第 31 步保持回令、公开状态和火场一致。从该步起重新采样后续通信过程，每一条随机流都完整配对采纳与拒绝。拒绝的终局收益（少烧为正）分别为 {datum['gains']} 格。即使同一回令在两条流上有益，也可能在另一条流造成较大损失。无条件采纳可复现纯 PPO；有选择地拒绝时，需要用未参与训练的场景衡量风险。"])
    notes=list((ROOT/'audit').glob('planner_transcription_*.json'))
    if notes:
        lines.extend(['','## 指令记录','',f'训练及小测期间规划工位报告了 {len(notes)} 条人员目标坐标转写笔误。首次签发的坐标已保留在指令库；相同公开快照的所有重放都使用首条指令。没有按事后效果删除样本。详见[审计目录](audit/)。'])
    if (ROOT/'diagnosis/v6_high_delay.md').exists():
        lines.extend(['','[第六版高延迟失利的逐指令复盘](diagnosis/v6_high_delay.md)'])
    updated=ROOT/'nonworse95/frozen.json'
    if updated.exists():
        res=read(updated)
        lines+=['','## 当前验收口径','',
             '用户在第七版八种子校准结束后、四种子独立确认开始前，将验收改为两个条件同时成立：至少 95% 的种子和时延配对不多烧，并且各配对等权的总体过火格数严格降低。每个配对先平均其通信重复。严格胜率另报。上面的零损失门槛用于记录历史迭代。',
             '', '| 第七版数据 | 配对数 | 胜 | 平 | 负 | 不劣率 | 严格胜率 | 平均过火差 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        labels={'pilot':'原四种子回归','v6_regression':'第六版旧八种子回归','independent_v7':'第七版八种子校准'}
        stats=[(labels[k],v) for k,v in res['known_panels'].items()]
        cp=ROOT/'nonworse95/confirmation.json'
        if cp.exists():stats.append(('四种子双随机流独立确认',read(cp)))
        for label,t in stats:
            lines.append(f"| {label} | {t['pairs']} | {t['wins']} | {t['ties']} | {t['losses']} | {t['nonworse_rate']:.1%} | {t['strict_win_rate']:.1%} | {t['mean_delta']:+.2f} |")
        lines.extend(['','[冻结的模型和验收协议](nonworse95/frozen.json)'])
    for name, rows in [('small_profile_results.csv',wide),('small_seed_results.csv',case_rows)]:
        if rows:
            with (ROOT / name).open('w', encoding='utf-8-sig', newline='') as out:
                writer=csv.DictWriter(out,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    render()
