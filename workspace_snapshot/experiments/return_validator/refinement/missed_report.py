"""Summarize all passed mission-change anchors, retaining ties and counterfactual harms."""
from statistics import mean, median
from . import precision_eval, missed_precision, precision_option
from .runtime import ROOT, read, atomic
from .. import report

OUT=ROOT/'diagnosis'


def run():
    all_rows=[]
    for seed,band,rep,t,h in missed_precision.jobs():
        d=ROOT/'missed_precision'/f'{seed}_{band}_{rep}_{t}'
        paired=read(d/'gains.json')
        assert h==paired['hash']
        tr=read(ROOT/precision_eval.FRESH/f'{seed}_{band}_{rep}_{precision_option.VERSION}/decisions.json')
        receipt=next(z for z in tr if z.get('arrival')==t)
        assert receipt['hash']==h and receipt['eligible_mission_change'] and receipt['accept']
        gains=paired['gains']
        assert len(gains)==3
        ref=read(ROOT/precision_eval.FRESH/f'{seed}_{band}_{rep}_accept/result.json')['burn']
        burn=read(d/'0_0.json')['burn']
        assert ref-burn==gains[0]
        for k in (1,2):
            assert read(d/f'{k}_1.json')['burn']-read(d/f'{k}_0.json')['burn']==gains[k]
        all_rows.append(dict(seed=seed,band=band,repeat=rep,arrival=t,actual_delay=receipt['elapsed'],
                             score=receipt['proposal_score'],ppo=ref,one_veto=burn,original=gains[0],
                             second=gains[1],third=gains[2],mean=mean(gains),minimum=min(gains),
                             maximum=max(gains),hash=h))
    assert len(all_rows)==10
    gain=[r['original'] for r in all_rows];wins=[v for v in gain if v>0]
    stable=[r for r in all_rows if r['minimum']>0]
    harmful=[r for r in all_rows if r['maximum']<0]
    mixed=[r for r in all_rows if r['minimum']<0<r['maximum']]
    primary=dict(strict_win=sum(g>0 for g in gain),tie=sum(g==0 for g in gain),loss=sum(g<0 for g in gain),
                 mean_saved=mean(gain),wins_mean=mean(wins) if wins else None,wins_median=median(wins) if wins else None,
                 maximum_saved=max(gain),maximum_harm=-min(gain),robust_help=len(stable),robust_harm=len(harmful),
                 sign_reversal=len(mixed),unique_worlds=len({r['seed'] for r in all_rows}))
    atomic(OUT/'v9_all_passed_missions.json',dict(summary=primary,anchors=all_rows))
    report.write_csv(OUT/'v9_all_passed_missions.csv',all_rows)
    bands=['自然','0–9','10–19','20–29','30–39','40–50']
    text=['# 第九版放行的全部十条任务变更指令','',
          '从每条真实回令到达、执行前的同一状态分叉。一边采纳原指令，另一边只否决这一次，退回本地 RL。之后两边都使用冻结 PPO，对后续成功回令一律采纳。三组后续通信流内分别配对到 600 步，大模型始终只看公开观测。少烧为正数。','',
          f"原始随机流下，如果把这十条全部否决，结果为 {primary['strict_win']} 胜、{primary['tie']} 平、{primary['loss']} 负。最大少烧 {primary['maximum_saved']} 格，最大多烧 {primary['maximum_harm']} 格。",
          f"三条后续流中，{len(stable)} 条始终受益，{len(harmful)} 条始终受损，{len(mixed)} 条收益变号。十条来自 {primary['unique_worlds']} 个不同火场。所有记录都是对已放行指令的假设干预，用于诊断漏判；第九版在该面板的实际否决仍为零。",'',
          '| 种子 | 时延档 | 重复 | 到达步 | 实际延迟 | 第九版评分 | 原始流少烧 | 替代流 A | 替代流 B |',
          '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in all_rows:
        text.append(f"| {r['seed']} | {bands[r['band']+1]} | {r['repeat']} | {r['arrival']} | {r['actual_delay']} | {r['score']:.2f} | {r['original']} | {r['second']} | {r['third']} |")
    (OUT/'v9_all_passed_missions.md').write_text('\n'.join(text)+'\n')
    print(primary,flush=True)


if __name__=='__main__':
    run()
