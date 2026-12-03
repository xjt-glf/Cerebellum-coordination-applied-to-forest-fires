from statistics import mean
from .runtime import ROOT,read,atomic


def report():
    d=ROOT/'diagnosis'
    observations=read(d/'natural_episodes.json')
    by_seed={}
    for r in observations:by_seed.setdefault(r['seed'],[]).append(r)
    delta=[mean(v['delta'] for v in group) for group in by_seed.values()]
    probes=[read(p) for p in d.glob('*_restore_*/comparison.json')]
    parts=[read(p) for p in d.glob('*_parts_*/comparison.json')]
    assert len(probes)==10 and len(parts)==9
    text=['# 自然时延组的误拒诊断','',
      f"50 个种子各 3 次重复，共 {len(observations)} 局。旧版校验器拒绝 {sum(r['vetoes'] for r in observations)}/{sum(r['delivered'] for r in observations)} 条成功回令，约 60.3%。对纯 PPO 是 25 胜、1 平、24 负；获胜种子平均少烧 {mean(-x for x in delta if x<0):.2f} 格，失利种子平均多烧 {mean(x for x in delta if x>0):.2f} 格。失败的幅度抵消了胜场收益。",'',
      '## 同状态恢复单条指令','',
      '从终局差最大的三个失利回合与两个收益最大的回合中，分别恢复首次和末次拒绝。每次只恢复一条，随后仍运行同一冻结的门控和原校验器。校验了到达前逐步轨迹相同。下表刻意包含极端回合，用于定位原因，不能估计总体发生率。正数表示恢复采纳后少烧。','',
      '| 种子 | 随机流 | 请求步 | 回令步 | 实际延迟 | 原轨迹对纯 PPO 差 | 恢复采纳后少烧 |',
      '|---:|---:|---:|---:|---:|---:|---:|']
    for z in sorted(probes,key=lambda x:(-x['delta'],x['arrival'])):
        text.append(f"| {z['seed']} | {z['rep']} | {z['request_t']} | {z['arrival']} | {z['elapsed']} | {z['delta']:+} | {z['cells_saved_by_restoring']:+} |")
    text+=['','## 人员与无人机指令拆分','',
        '在同一回令锚点再分叉。所有实验性采纳均记录相同的采纳状态。表中是第 600 步的过火格数；仅人员使用本地 RL 无人机，仅无人机维持原有人员任务。各分支的后续状态会改变，两个模块的贡献不能直接相加。','',
        '| 种子和流 | 实际拒绝 | 记录采纳但无新人员指令、无人机用 RL | 仅原无人机指令 | 仅原人员指令 | 完整指令 |',
        '|---|---:|---:|---:|---:|---:|']
    for s,r in ((19791761,0),(19715296,1),(19756088,1)):
        group={z['mode']:z for z in parts if z['seed']==s and z['rep']==r}
        q=min((z for z in probes if z['seed']==s and z['rep']==r),key=lambda z:z['arrival'])
        text.append(f"| {s} / {r} | {q['burn']} | {group['neither']['burn']} | {group['air']['burn']} | {group['crew']['burn']} | {q['restored_burn']} |")
    text+=['','## 对训练的影响','',
        '原校验器以 0.5 的策略采纳概率切分动作，分数未做过“退回 RL 能否降低终局过火”的校准。后两轮 PPO 每批仅有 63 和 53 次决策，多次拒绝共用同条轨迹的终局反馈。在出现大额损失的回合里，逐条恢复能够区分真正有影响的前期指令与无影响的末次拒绝。该对照支持重新分配训练信用；具体损失有多少来自奖励、表示或样本量，仍需消融才能分开估计。','',
        '新版保留默认采纳，用独立训练世界分别实际执行一次拒绝和全部采纳，追踪到第 600 步。模型学习拒绝相对默认策略的终局收益和损失幅度。在本轮小试约束下每局最多拒绝一次，以使训练中的后续策略和部署一致。原自然时延 50 种子的诊断结果仅用于发现机制，不进入拟合或新模型的前瞻验收。']
    (d/'natural.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':report()
