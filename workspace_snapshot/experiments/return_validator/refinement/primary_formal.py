"""Frozen 50-world re-evaluation. Run only after the independent small confirmation passes."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import lru_cache
from statistics import mean
from pathlib import Path
import numpy as np

from . import primary,first_arrival,geometry,runtime,rare_events,late_veto_probe
from .runtime import ROOT,read,atomic,digest
from .. import report,common,engine
from ...joint_control.fire_gate import planner
from ...joint_control.return_gate import screen

RELEASE=os.environ.get('RETURN_VALIDATOR_RELEASE','v7')
ENCODER=geometry.encode
if RELEASE=='v11':
    from . import sensing_eval,sensing_policy,air_contrast
    OUT=sensing_eval.STORE/'benchmark'
    V=sensing_policy.VERSION
    POLICY=sensing_policy.Policy
    ENCODER=air_contrast.encode
    FROZEN=sensing_eval.STORE/'frozen.json'
    CONFIRM=sensing_eval.STORE/f'{sensing_eval.PANEL}.json'
elif RELEASE=='v9':
    from . import precision_eval,precision_option
    OUT=precision_eval.OUT/'benchmark'
    V=precision_option.VERSION
    POLICY=precision_option.Policy
    FROZEN=precision_eval.OUT/'frozen.json'
    CONFIRM=precision_eval.OUT/f'{precision_eval.FRESH}.json'
elif RELEASE=='v7':
    OUT=primary.OUT
    V=primary.V
    POLICY=first_arrival.Policy
    FROZEN=primary.MANIFEST
    CONFIRM=OUT/'confirmation.json'
else:raise ValueError(RELEASE)
FORMAL=OUT/'formal'
TABLES=OUT/'tables'
REPO=ROOT.parents[1]


@lru_cache(maxsize=1)
def permit():
    ck=read(FROZEN);sc=read(CONFIRM)
    assert ck['candidate']==V and ck['gate']==common.GATE_SHA and sc['checkpoint']==ck['checkpoint']
    assert all(digest(REPO/path)==finger for path,finger in ck['dependencies'].items())
    if RELEASE=='v11':
        assert ck['registration']==digest(sensing_eval.REG)
        reg=read(sensing_eval.REG)
        assert tuple(reg['formal_worlds'])==common.SEEDS and tuple(reg['profiles'])==primary.PROFILES
        results=read(ROOT/sensing_eval.PANEL/f'{V}.json')
        measured=primary.evaluate_summary(results)
        assert sc['primary']==measured and measured['passed'] and sc['stable']
        assert len(sc['beneficial_worlds'])>=2 and sc['interventions']['beneficial_veto']>sc['interventions']['harmful_veto']
    elif RELEASE=='v9':
        assert ck['registration']==digest(precision_eval.REG)
        reg=read(precision_eval.REG)
        assert tuple(reg['formal_worlds'])==common.SEEDS and tuple(reg['profiles'])==primary.PROFILES
        results=read(ROOT/precision_eval.FRESH/f'{V}.json')
        recalculated=primary.evaluate_summary(results)
        assert sc['primary']==recalculated and recalculated['passed']
    else:
        confirm_path=ROOT/'confirmation'/f'{V}.json'
        assert sc['paired_file_sha256']==digest(confirm_path) and sc['passed']
        assert primary.evaluate_summary(read(confirm_path))['passed']
        assert tuple(ck['formal_worlds'])==common.SEEDS and tuple(ck['profiles'])==primary.PROFILES
    return ck


def control(s,b,r,arm):
    older=common.baseline(s,b,r,arm)
    if (older/'result.json').is_file():return older
    return runtime.STORE/'runs'/f'{s}_{-1 if arm=="rl" else b}_{r}_{arm}'


def ensure_control(s,b,r,arm):
    d=control(s,b,r,arm)
    if (d/'result.json').exists():return d
    assert b>=0 and arm in ('always','ranked1'),'Registered original control is missing'
    screen.STORE=runtime.STORE
    (screen.STORE/'runs').mkdir(exist_ok=True)
    screen.obtain=runtime.obtain;screen.play((s,b,r,arm))
    assert (d/'result.json').exists()
    return d


def run_pair(job):
    ck=permit();s,b,r=job
    controls=[ensure_control(s,b,r,a) for a in ('rl','always','ranked1')]
    d=FORMAL/f'{s}_{b}_{r}'
    if not (d/'complete.json').exists():
        runtime.configure();engine.encode=ENCODER
        verifier=POLICY(ROOT/'models'/f'{V}.npz')
        result,_=engine.run(s,b,r,verifier,f'formal_primary_{s}_{b}_{r}',d)
        assert result['rejected']<=1
        atomic(d/'complete.json',dict(checkpoint=ck['checkpoint'],result=digest(d/'result.json')))
    else:assert read(d/'complete.json')==dict(checkpoint=ck['checkpoint'],result=digest(d/'result.json'))
    allruns=[read(p/'result.json') for p in [*controls,d]]
    assert len({z['initial'] for z in allruns})==1
    if not allruns[-1]['rejected']:assert digest(d/'steps.json')==digest(controls[-1]/'steps.json')
    return (s,b,r),[z['burn'] for z in allruns],rare_events.paired_run(controls[-1],d)


@lru_cache(maxsize=2048)
def signed(h):
    for source in (runtime.STORE,common.STATION,common.PREVIOUS):
        path=source/'answers'/h
        if path.exists():
            ans=read(path)
            assert h==ans['hash']==planner.key(ans['observation'])
            assert ans['author_model']=='gpt-6.1-sol' and ans['shard']==int(h[:8],16)%3
            assert planner.decode(ans['observation'],ans['raw'],ans['plan']['review'])==ans['plan']
            return ans
    raise FileNotFoundError(h)


def audit(d,s,b,r,arm,ck):
    verifier=POLICY(ROOT/'models'/f'{V}.npz') if arm=='verified' else None
    result=report.audit(d,s,b,r,arm,ck,order_lookup=signed,feature_encoder=ENCODER,return_policy=verifier)
    if arm=='verified':assert result['rejected']<=1
    return result


def summarize_profiles(b):
    ck=permit()
    runs,pairs,table,_=report.profile(b,dict(verifier_sha256=ck['checkpoint']),candidate_root=FORMAL,
                                      control_path=control,checker=audit)
    assert len(runs)==600 and len(pairs)==50
    d=OUT/'profiles';d.mkdir(exist_ok=True)
    report.write_csv(d/f'{b}_rollouts.csv',runs)
    report.write_csv(d/f'{b}_paired.csv',pairs)
    interventions=[rare_events.paired_run(control(s,b,r,'ranked1'),FORMAL/f'{s}_{b}_{r}') for s in common.SEEDS for r in range(3)]
    atomic(d/f'{b}_interventions.json',dict(metrics=rare_events.metrics(interventions),episodes=interventions))
    atomic(d/f'{b}.json',dict(band=b,table=table,stats=primary.measure(v['delta_versus_ppo'] for v in pairs)))
    return table,pairs,runs


def paired_ci(pairs):
    z=np.array([mean(p['delta_versus_ppo'] for p in pairs if p['seed']==s) for s in common.SEEDS])
    lo,hi=np.quantile(np.random.default_rng(20261127).choice(z,(10000,len(z))).mean(1),[.025,.975])
    return [float(lo),float(hi)]


def publish():
    ck=permit();tables={};allrows=[];episodes=[]
    for b in primary.PROFILES:
        tables[b],pairs,runs=summarize_profiles(b)
        allrows.extend(pairs);episodes.extend(runs)
    assert len(allrows)==300 and len(episodes)==3600
    TABLES.mkdir(exist_ok=True)
    report.write_csv(TABLES/'paired_seeds.csv',allrows);report.write_csv(TABLES/'paired_episodes.csv',episodes)
    final=primary.measure(x['delta_versus_ppo'] for x in allrows)
    final.update(seed_clustered_paired_ci95=paired_ci(allrows),worlds=50,settings=6,repeats=3,checkpoint=ck['checkpoint'])
    by_band={b:read(OUT/'profiles'/f'{b}_interventions.json') for b in primary.PROFILES}
    individuals=[z for b in primary.PROFILES for z in by_band[b]['episodes']]
    report.write_csv(TABLES/'verification_interventions.csv',individuals)
    full_interventions=rare_events.metrics(individuals)
    final['interventions']=full_interventions
    overall=[]
    for i,label in enumerate(report.LABELS):
        overall.append(dict(方法=label,**{k:mean(tables[b][i][k] for b in primary.PROFILES) for k in report.KEYS},
                   **{'natural_'+k:tables[-1][i][k] for k in report.KEYS}))
    bands=[('总体（六种设置等权）',overall,final)]+[
        (report.NAMES[b+1],tables[b],primary.measure(z['delta_versus_ppo'] for z in allrows if z['band']==b)) for b in range(5)]
    lines=['# 冻结 PPO 与回令校验器的 50 场景评估','',
           '50 个种子，6 种时延，每种 3 条配对通信随机流，每条运行 600 步。先按种子和时延对三条随机流的过火差取平均。差为零计平局。总体均值对 300 个配对等权。原 50 个种子曾用于早期门控评估，此处是固定基准复测。','']
    for i,(title,table,stats) in enumerate(bands):
        it=full_interventions if i==0 else by_band[i-1]['metrics']
        machine=[dict(row,strict_benefit_per_veto=it['strict_benefit_per_veto'] if j==3 else None,
                      mean_saved_in_wins=it['mean_saved_in_wins'] if j==3 else None,
                      max_saved=it['largest_save']['saved'] if j==3 and it['largest_save'] else None,
                      max_harm=-it['largest_harm']['saved'] if j==3 and it['largest_harm'] else None)
                 for j,row in enumerate(table)]
        report.write_csv(TABLES/f'{i:02d}_profile.csv',machine)
        lines.extend([f'## {title}','','| 方法 | 过火格数 ↓ | 探索率 | 覆盖率 | 融合指标 | 平均请求数 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for row in table:
            lines.append(f"| {row['方法']} | {row['burn']:.2f} | {row['exploration']:.2%} | {row['coverage']:.2%} | {row['fusion']:.2%} | {row['requests']:.2f} |")
        lines.extend(['',f"校验器对冻结 PPO 为 {stats['wins']} 胜、{stats['ties']} 平、{stats['losses']} 负，严格胜率 {stats['strict_win_rate']:.2%}，不劣率 {stats['nonworse_rate']:.2%}，平均过火差 {stats['mean_delta']:+.2f} 格。",''])
        lines.extend([rare_events.text_line(it),''])
    if RELEASE=='v7':
        probe=read(OUT/'interventions/timing_probe_registration.json')
        altrows=[late_veto_probe.restricted(r,probe['horizon']) for r in individuals]
        alt=rare_events.metrics(altrows)
        atomic(OUT/'secondary_timing.json',dict(horizon=probe['horizon'],primary=full_interventions,secondary=alt,
            definition='Exact derived outcome by choosing the simulated control path whenever the first veto was after the learned horizon. Secondary endpoint.'))
        lines.extend(['## 次要分析：晚到否决的作用','',
            f"训练数据确定的第 {probe['horizon']} 步截止点。在冻结校验器基础上，超过该步全部采纳，按单次否决协议从两条已实际运行的轨迹精确推导。"+rare_events.text_line(alt),''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    atomic(OUT/'final.json',final)
    return final


def run(workers):
    permit();OUT.mkdir(exist_ok=True);FORMAL.mkdir(exist_ok=True)
    jobs=[(s,b,r) for b in primary.PROFILES for s in common.SEEDS for r in range(3)]
    sources={str(Path(m.__file__).relative_to(REPO)):digest(Path(m.__file__)) for m in (primary,report,rare_events,late_veto_probe)}
    sources[str(Path(__file__).resolve().relative_to(REPO))]=digest(Path(__file__))
    record=dict(candidate=permit()['checkpoint'],confirmation=digest(CONFIRM),analysis_sources=sources,
                original_frozen_controls='Reuse only matching initial conditions, checkpoint, planner identity and service samples. Per-profile audit replays timing and every verifier action.')
    lock=OUT/'formal_manifest.json'
    if lock.exists():assert read(lock)==record
    else:atomic(lock,record)
    collected={};rows=[];counts={};interventions=[];remaining=iter(jobs)
    with ProcessPoolExecutor(workers) as pool:
        active=set()
        def refill():
            while len(active)<2*workers:
                j=next(remaining,None)
                if j is None:break
                active.add(pool.submit(run_pair,j))
        refill()
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                active.remove(future)
                (s,b,r),vals,effect=future.result()
                streams=collected.setdefault((s,b),{})
                streams[r]=(vals,effect)
                if len(streams)!=3:continue
                arm_values=[v for v,e in streams.values()]
                means=list(map(mean,zip(*arm_values)))
                interventions.extend(e for v,e in streams.values())
                rows.append(dict(seed=s,band=b,rl=means[0],always_hold=means[1],ppo=means[2],verified=means[3],
                                delta_versus_ppo=mean(v[3]-v[2] for v in arm_values)))
                counts[b]=counts.get(b,0)+1
                report.write_csv(OUT/'paired_progress.csv',rows)
                atomic(OUT/'progress.json',dict(completed_seed_profiles=len(rows),target=300,per_profile=counts,
                     observed_only=primary.measure(x['delta_versus_ppo'] for x in rows),
                     observed_interventions=rare_events.metrics(interventions)))
                if counts[b]==50:summarize_profiles(b)
            refill()
    print(publish(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=9);ap.add_argument('--publish',action='store_true')
    args=ap.parse_args()
    if args.publish:print(publish())
    else:run(args.workers)
