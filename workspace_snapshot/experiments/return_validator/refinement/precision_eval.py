"""Evaluate a targeted sparse verifier, keeping retired tests and a fresh panel separate."""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import small,primary,precision_option as candidate,rare_events,geometry
from .runtime import ROOT,read,atomic,digest
from .. import common,report,engine

OUT=ROOT/'precision_v9'
FRESH='precision_v9_fresh'
OLD=[('nonworse95_v7_confirmation','confirmation',tuple(range(18427201,18427205)),(0,1)),
     ('v6_old','independent_v6',tuple(range(18327501,18327509)),(0,)),
     ('v7_old','independent_v7',tuple(range(18327601,18327609)),(0,))]
REG=OUT/'registration.json'


def register():
    OUT.mkdir(exist_ok=True)
    doc=dict(candidate=candidate.VERSION,gate=common.GATE_SHA,new_training_worlds=list(candidate.TRAIN),
        retrospective=[dict(panel=k,source=src,seeds=list(ss),repeats=list(rs)) for k,src,ss,rs in OLD],
        fresh_panel=FRESH,fresh_seeds=list(candidate.TEST),fresh_repeats=[0,1],profiles=list(small.PROFILES),
        target='At least 95% of seed-by-delay paired differences (averaged over repeats) <=0, and equal-pair mean <0.',
        intervention_metrics='Report total arrivals, triggered episodes, wins / ties / losses, strict wins per veto, conditional mean/median saved on wins, max saved and max harmed, with paired seed/profile/repeat.',
        scope='Only a first eligible early mission mismatch may be vetoed. Covers an ongoing deployment whose old staging plan crosses the first public fire report. Does not veto merely for high latency.',
        policy_selection='Fit on actual three-future matched terminal gains. All three old panels retained as retrospective; no candidate or threshold changes after freeze and before scoring the fresh eight worlds.',
        endpoint_defined_before_opening_fresh=True,formal_worlds=list(common.SEEDS),formal_repeats=[0,1,2])
    if REG.exists():assert read(REG)==doc
    else:atomic(REG,doc)


def execute(panel,seeds,repeats,arm,workers=7):
    (ROOT/panel).mkdir(exist_ok=True)
    tasks=[(panel,s,b,r,arm) for s in seeds for b in small.PROFILES for r in repeats]
    with ProcessPoolExecutor(workers) as pool:list(pool.map(small.rollout,tasks))


def link_controls(panel,source,seeds,reps):
    d=ROOT/panel;d.mkdir(exist_ok=True)
    for s in seeds:
        for b in small.PROFILES:
            for r in reps:
                name=f'{s}_{b}_{r}_accept';orig=ROOT/source/name;target=d/name
                assert (orig/'validated.json').exists()
                if not target.exists():target.symlink_to(orig,target_is_directory=True)
                assert target.resolve()==orig.resolve()


def score(panel,seeds,reps):
    small.PANELS[panel]=(seeds,reps)
    try:z=small.score(panel,candidate.VERSION)
    finally:del small.PANELS[panel]
    primary_stats=primary.evaluate_summary(z);rows=[]
    for s in seeds:
        for b in small.PROFILES:
            for r in reps:
                d=ROOT/panel
                rows.append(rare_events.paired_run(d/f'{s}_{b}_{r}_accept',d/f'{s}_{b}_{r}_{candidate.VERSION}'))
    per_band=[dict(band=b,primary=primary.measure(v['delta'] for v in z['details'] if v['band']==b),
                  interventions=rare_events.metrics([v for v in rows if v['band']==b])) for b in small.PROFILES]
    report.write_csv(OUT/f'{panel}_episodes.csv',rows)
    report.write_csv(OUT/f'{panel}_seed_pairs.csv',z['details'])
    output=dict(primary=primary_stats,interventions=rare_events.metrics(rows),profile_breakdown=per_band,
                checkpoint=digest(ROOT/'models'/f'{candidate.VERSION}.npz'))
    atomic(OUT/f'{panel}.json',output)
    print(panel,primary_stats,rare_events.text_line(output['interventions']),flush=True)
    render()
    return output


def render():
    lines=['# 稀疏任务变更校验器','',
        '每次回令对比请求时与到达时公开的火情、人员任务及大模型指令。训练回报来自同一状态下采纳与退回 RL 的终局过火差，每个候选训练状态使用三条配对后续通信流。正式门控 PPO 保持冻结。','',
        '不劣率按种子与时延的配对计算，先平均该配对的重复流。以下关于出手的统计按单条 600 步试验计算。背景平局与出手后平局分开记录。','',
        '| 面板 | 配对数 | 不劣率 | 严格胜率 | 总体少烧 | 否决 / 成功回令 | 出手后胜 / 平 / 负 | 出手有效率 | 胜局平均少烧 | 最大少烧 | 最大多烧 |',
        '|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|']
    for name,label in [('nonworse95_v7_confirmation','第七版失利确认面板（回归）'),('v6_old','第六版已看八种子（回归）'),('v7_old','第七版已看八种子（回归）'),(FRESH,'全新八种子，两次重复')]:
        p=OUT/f'{name}.json'
        if not p.exists():continue
        z=read(p);a=z['primary'];it=z['interventions'];peak=it['largest_save'];loss=it['largest_harm']
        def fmt(x,pat):return format(x,pat) if x is not None else '—'
        lines.append(f"| {label} | {a['pairs']} | {a['nonworse_rate']:.1%} | {a['strict_win_rate']:.1%} | {-a['mean_delta']:.2f} | {it['vetoes']} / {it['successful_returns']} | {it['beneficial_veto']} / {it['neutral_veto']} / {it['harmful_veto']} | {fmt(it['strict_benefit_per_veto'],'.1%')} | {fmt(it['mean_saved_in_wins'],'.1f')} | {peak['saved'] if peak else '—'} | {-loss['saved'] if loss else 0} |")
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def run():
    register()
    path=ROOT/'models'/f'{candidate.VERSION}.json'
    while not path.exists():
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(5)
    m=read(path);npz=path.with_suffix('.npz');assert m['sha256']==digest(npz)
    root=ROOT.parents[1]
    files=[npz,candidate.PARENT,*[Path(mod.__file__) for mod in (candidate,geometry,engine,candidate.arrival_shift,candidate.value)]]
    frozen=dict(candidate=candidate.VERSION,checkpoint=digest(npz),gate=common.GATE_SHA,registration=digest(REG),
                dependencies={str(p.relative_to(root)):digest(p) for p in files})
    f=OUT/'frozen.json'
    if f.exists():assert frozen==read(f)
    else:atomic(f,frozen)
    for label,source,seeds,reps in OLD:
        link_controls(label,source,seeds,reps)
        execute(label,seeds,reps,candidate.VERSION)
        score(label,seeds,reps)
    # The control job is independent and can be generated in parallel. Results are
    # inspected only after the candidate was frozen and both paired arms are finished.
    execute(FRESH,candidate.TEST,(0,1),candidate.VERSION)
    while len(list((ROOT/FRESH).glob('*_accept/validated.json')))<len(candidate.TEST)*6*2:
        time.sleep(5)
    score(FRESH,candidate.TEST,(0,1))


if __name__=='__main__':
    import sys
    if sys.argv[1]=='controls':
        register();execute(FRESH,candidate.TEST,(0,1),'accept',4)
    else:run()
