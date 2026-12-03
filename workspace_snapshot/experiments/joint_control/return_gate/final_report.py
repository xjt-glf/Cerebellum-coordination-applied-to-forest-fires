"""Aggregate every registered formal run, retaining seed-level uncertainty and trade-offs."""
import csv
from collections import defaultdict
import numpy as np
from .sealed import FOLDER,REGISTRY,verify
from .screen import STORE
from .paired_figures import formal
from ..fire_gate.protocol import read,atomic


def main():
    config=read(REGISTRY);ck=verify();model=ck['candidate']
    result=read(FOLDER/'primary.json')
    formal()
    with (FOLDER/'seed_metrics.csv').open() as f:rows=list(csv.DictReader(f))
    by=defaultdict(dict)
    for r in rows:by[int(r['seed'])][r['arm']]={k:float(r[k]) for k in ['burn','coverage','exploration','fusion','requests']}
    assert set(by)==set(config['sealed_test_seeds']) and all(len(v)==4 for v in by.values())
    seeds=config['sealed_test_seeds'];arms=['rl','h3','always',model]
    means={a:{k:float(np.mean([by[s][a][k] for s in seeds])) for k in by[seeds[0]][a]} for a in arms}
    paired={}
    for a in arms[:-1]:
        diffs=np.array([by[s][model]['burn']-by[s][a]['burn'] for s in seeds])
        rng=np.random.default_rng(204311)
        boot=diffs[rng.integers(len(seeds),size=(20000,len(seeds)))].mean(1)
        paired[a]=dict(wins=int((diffs<0).sum()),ties=int((diffs==0).sum()),losses=int((diffs>0).sum()),
            mean_delta=float(diffs.mean()),mean_delta_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
    assert paired['always']['wins']==result['wins']
    pooled={}
    for a in ['always',model]:
        delays=[];counts=np.zeros(3,dtype=int)
        for s in seeds:
            for r in range(config['test_runs_per_seed']):
                root=STORE/'runs'/f'{s}_-1_{r}_{a}'
                delays.extend(v['sample']['delay'] for v in read(root/'requests.json'))
                counts+=np.bincount([v['action'] for v in read(root/'decisions.json')],minlength=3)
        pooled[a]=dict(requests=len(delays),sampled_delay_mean=float(np.mean(delays)),
            sampled_delay_p90=float(np.quantile(delays,.90)),sampled_delay_range=[min(delays),max(delays)],
            actions_L_QH_QR=counts.tolist())
    atomic(FOLDER/'overview.json',dict(seed_count=len(seeds),runs_per_seed=config['test_runs_per_seed'],means=means,
        pairwise=paired,requests=pooled,strict_best=result['strict_best_among_four'],
        exact_lower95=result['one_sided_95_exact_lower'],pvalue_vs_80=result['pvalue_vs_80']))
    text=['# 三动作门控正式评估','',
        f"冻结模型 `{model}`。{len(seeds)} 个封存火场，每场三条配对网络随机流，每局 600 步。按火场内三次平均过火格数判严格胜负。",'',
        f"相对持续调用，三动作 PPO 门控赢 {paired['always']['wins']} 场，平 {paired['always']['ties']} 场，输 {paired['always']['losses']} 场。胜率的单侧 95% 精确下界为 {100*result['one_sided_95_exact_lower']:.1f}%。在四组中单独最优的火场有 {result['strict_best_among_four']} 个。",'',
        '| 方法 | 过火格数 | 平均探索率 | 平均覆盖率 | 融合指标 | 每局请求数 |','|---|---:|---:|---:|---:|---:|']
    for a,label in zip(arms,['纯 RL','H3','持续调用，等待沿用旧规划','三动作 PPO 门控']):
        m=means[a];text.append(f"| {label} | {m['burn']:.2f} | {100*m['exploration']:.2f}% | {100*m['coverage']:.2f}% | {100*m['fusion']:.2f}% | {m['requests']:.2f} |")
    text+=['','所有组按相同的火场和网络随机流配对。GPT-6.1 Sol 规划者只接收请求时的公开快照。两组对同一公开快照复用同一条原始指令。无请求的纯本地组可复用同一火场中经核验的确定性轨迹。',
        '','[逐种子四组数据](seed_metrics.csv) · [正式胜率与精确下界](primary.json) · [比较图](paired_fire.png) · [模型和协议指纹](candidate.json)']
    l,qh,qr=pooled[model]['actions_L_QH_QR']
    text+=['','## 学到的行为','',
        f'正式集共选本地 RL {l} 次，请求并在等待时用 RL {qr} 次，请求并沿用旧规划 {qh} 次。门控在五档延迟开发实验中随延迟增大而降低请求频率，正式成绩主要支持请求时机的选择。三种动作共用经回放核验的执行器。',
        '','[五档延迟对照](../development/ranked1_all_five_bands.csv) · [五档折线图](../development/ranked1_all_five_bands.png) · [训练谱系](training_lineage.json) · [迭代总表](../development/candidate_ledger.csv)']
    audit_path=STORE/'planner_order_audit.json'
    if audit_path.exists():
        sensitivity=read(audit_path)['sensitivity']
        ids=', '.join(map(str,sensitivity['formal_seeds_with_accepted_flagged_orders']))
        worst=sensitivity['conservative_wins_if_every_affected_win_reversed']
        text+=['','## 规划者复核','',
            f'规划者在封存后报告三条人员指令偏离其原意，一条开发指令未采纳，一条在开发场景执行，一条在正式场景 {ids} 的持续调用组执行。主分析保留原始指令和全部种子。若把受影响的正式胜场全部改计为负，门控仍有 {worst}/{len(seeds)} 胜。此数为判胜敏感性计算，替代指令的实际过火面积未知。',
            '','[原始指令、执行组与敏感性核对](../planner_order_audit.json)']
    (FOLDER/'README.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()
