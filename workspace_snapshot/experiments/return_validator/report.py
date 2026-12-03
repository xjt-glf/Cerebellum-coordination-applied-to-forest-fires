"""Only publish six complete tables when all registered episodes pass paired audit."""
import csv
import json
from pathlib import Path
from statistics import mean
from functools import lru_cache

from .common import ROOT,SEEDS,STATION,PREVIOUS,GATE_SHA,read,atomic,digest,baseline
from .evaluate import MANIFEST,frozen
from .engine import encode
import numpy as np
from ..joint_control.fire_gate import planner
from ..joint_control.fire_gate.protocol import Banded,arrival
from ..mac_gate.latency import Latency,timing

PROFILES=(-1,0,1,2,3,4)
LABELS=('纯 RL','持续调用（等待时沿用旧规划）','冻结 PPO 门控','冻结 PPO 门控＋置信度校验')
CODES=('rl','always','ranked1','verified')
NAMES=('总体（自然时延）','0–9 步','10–19 步','20–29 步','30–39 步','40–50 步')
KEYS=('burn','coverage','exploration','fusion','requests','adopted','rejected')
TABLES=ROOT/'tables'


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,rows[0].keys());w.writeheader();w.writerows(rows)
    tmp.replace(path)


@lru_cache(maxsize=512)
def answer(h):
    path=STATION/'answers'/h
    if not path.exists():path=PREVIOUS/'answers'/h
    r=read(path)
    assert h==r['hash']==planner.key(r['observation'])
    assert r['author_model']=='gpt-6.1-sol' and r['shard']==int(h[:8],16)%3
    assert planner.decode(r['observation'],r['raw'],r['plan']['review'])==r['plan']
    return r


def audit(d,s,b,r,arm,ck,*,order_lookup=None,feature_encoder=None,return_policy=None):
    lookup=order_lookup or answer
    encode_arrival=feature_encoder or encode
    summary=read(d/'result.json')
    assert summary['seed']==s and summary['repeat']==r
    assert summary['band']==(b if arm!='rl' else -1)
    steps=read(d/'steps.json')
    assert len(steps)==600 and all(v['t']==i+1 for i,v in enumerate(steps))
    assert summary['burn']==steps[-1]['burned']
    for k in ('coverage','exploration'):
        assert abs(summary[k]-mean(v[k] for v in steps))<1e-8
    summary['fusion']=(summary['coverage']+summary['exploration'])/2
    if arm=='rl':
        assert summary['requests']==summary['adopted']==0 and summary['arm']=='rl'
        return dict(summary,rejected=0)
    verified=(arm=='verified')
    if verified:
        done=read(d/'complete.json')
        assert done==dict(checkpoint=ck['verifier_sha256'],result=digest(d/'result.json'))
        assert summary['gate_sha256']==GATE_SHA
    else:
        assert summary['arm']==arm and summary['policy_hash']==(GATE_SHA if arm=='ranked1' else 'always')
    service_seed=s+70000+1_000_003*r
    svc=Latency(service_seed) if b==-1 else Banded(service_seed,b)
    decisions=read(d/'decisions.json')
    assert decisions[0]['t']==0 and decisions[-1]['end']==600
    assert all(a['end']==c['t'] for a,c in zip(decisions,decisions[1:]))
    req=([v for v in decisions if v['gate']] if verified else read(d/'requests.json'))
    assert len(req)==summary['requests']
    events=read(d/'execution.json')
    success=accepted=rejected=0
    for event in req:
        original=lookup(event['hash']);obs=original['observation'];t=obs['t'];sample=event['sample'];action=event['gate' if verified else 'choice']
        assert t==event['t'] and svc.sample(obs,obs['delay_prediction'])==sample
        tm=(timing if b==-1 else arrival)(t,sample['delay'],sample['failure'])
        assert event['wait']==tm['wait'] and event['status']==tm['status']
        wait=[v for v in events if v['phase']=='waiting' and t<=v['t']<t+tm['wait']]
        assert sum(v['duration'] for v in wait)==tm['wait']
        assert all(v['source']==('hold_existing' if action==1 else 'local_rl') for v in wait)
        if not tm['accepted']:
            assert 'accept' not in event
            continue
        success+=1
        if verified:
            assert event['arrival']==t+tm['wait'] and event['elapsed']==tm['wait']
            assert abs(event['x'][0]-event['elapsed']/50)<1e-6
            x=encode_arrival(obs,event['public_arrival'],original['plan'])
            assert np.array_equal(x,event['x'])
            choice,info=(return_policy if return_policy is not None else frozen()[1])(x)
            assert event['accept']==int(choice) and abs(info['probability_accept']-event['probability_accept'])<1e-6
        if verified and not event['accept']:
            rejected+=1
            local=[v for v in events if v['t']==event['arrival'] and v['phase']=='rejected']
            assert len(local)==1 and local[0]['source']=='local_rl' and local[0]['duration']==tm['formal_steps']
        else:accepted+=1
    assert success==accepted+rejected and summary['adopted']==accepted and summary.get('rejected',0)==rejected
    return dict(summary,rejected=rejected)


def completion():
    expected=len(SEEDS)*len(PROFILES)*3
    closed=sum(1 for p in (ROOT/'formal').glob('*/complete.json'))
    fixed=sum(1 for p in (STATION/'runs').glob('*/result.json'))
    print(json.dumps(dict(frozen=MANIFEST.exists(),completed_verifier=closed,expected_verifier=expected,
                          completed_new_baselines=fixed,expected_new_baselines=1500)))
    return closed==expected and fixed==1500


def profile(b,ck,*,candidate_root=None,control_path=baseline,checker=audit):
    formal_root=candidate_root or ROOT/'formal'
    runs=[]
    rows=[]
    score={}
    for s in SEEDS:
        vals={}
        for arm in CODES:
            streams=[]
            for r in range(3):
                d=formal_root/f'{s}_{b}_{r}' if arm=='verified' else control_path(s,b,r,arm)
                v=checker(d,s,b,r,arm,ck)
                runs.append(dict(seed=s,band=b,repeat=r,arm=arm,initial=v['initial'],
                                 **{k:v[k] for k in KEYS},source=str(d.relative_to(ROOT.parent.parent))))
                streams.append(v)
            vals[arm]={k:mean(v[k] for v in streams) for k in KEYS}
        group=runs[-12:]
        assert len({z['initial'] for z in group})==1
        for r in range(3):
            a=group[6+r];v=group[9+r]
            if v['rejected']==0:
                assert all(v[k]==a[k] for k in KEYS),('accept-all trajectory mismatch',s,b,r)
                assert digest(ROOT.parent.parent/v['source']/'steps.json')==digest(ROOT.parent.parent/a['source']/'steps.json')
        score[s]=vals
        rows.append(dict(seed=s,band=b,**{arm:sum(z['burn'] for z in group if z['arm']==arm)/3 for arm in CODES},
                  delta_versus_ppo=vals['verified']['burn']-vals['ranked1']['burn'],
                  baseline_deliveries_total=sum(z['adopted'] for z in group if z['arm']=='ranked1'),
                  candidate_rejections_total=sum(z['rejected'] for z in group if z['arm']=='verified'),
                  rejected=vals['verified']['rejected']))
    winners=[s for s in SEEDS if score[s]['verified']['burn']<score[s]['ranked1']['burn']]
    table=[{**{'方法':lab},**{k:mean(score[s][arm][k] for s in SEEDS) for k in KEYS}}
               for lab,arm in zip(LABELS,CODES)]
    return runs,rows,table,winners


def publish():
    assert completion(),'Incomplete experiment'
    ck=read(MANIFEST)
    assert ck['registration']==digest(ROOT/'protocol.json')
    TABLES.mkdir(exist_ok=True)
    runs=[];rows=[];pooled={};wins={}
    for b in PROFILES:
        arm_runs,paired,pooled[b],wins[b]=profile(b,ck)
        runs.extend(arm_runs)
        rows.extend(paired)
    write_csv(TABLES/'paired_rollouts.csv',runs)
    write_csv(TABLES/'paired_seeds.csv',rows)
    means=pooled[-1]
    for i,z in enumerate(means):
        for k in KEYS:z['five_bands_'+k]=mean(pooled[b][i][k] for b in range(5))
        for k in KEYS:z['all_six_'+k]=mean(pooled[b][i][k] for b in PROFILES)
    text=['# 延迟指令置信度校验实验','',
          '采用同一组 50 个场景，每个场景三条配对通信随机流，每条 600 步。过火格数越低越好。覆盖率、探索率和融合指标均按 600 步取平均。每个场景权重相同。','',
          '总表以此前的自然时延为主，并列五个固定档等权及全部六种设置等权的过火格数。总表 CSV 提供三种汇总口径的全部指标。持续调用在首次无旧规划时使用本地 RL。','']
    for idx,(b,title) in enumerate(zip(PROFILES,NAMES)):
        tab=pooled[b];write_csv(TABLES/f'{idx:02d}_profile_{b}.csv',tab)
        text+=['## '+title,'']
        headers=['方法','过火格数 ↓','探索率','覆盖率','融合指标','请求数','采纳数','拒绝数']
        if b==-1:headers+=['五档平均过火','六种设置平均过火']
        text+=['| '+' | '.join(headers)+' |','|'+ '|'.join(['---']*len(headers))+'|']
        for z in tab:
            ns=[z['方法'],f"{z['burn']:.2f}",*[f'{z[k]:.1%}' for k in ('exploration','coverage','fusion')],
                *[f'{z[k]:.2f}' for k in ('requests','adopted','rejected')]]
            if b==-1:ns.extend(f'{z[k]:.2f}' for k in ('five_bands_burn','all_six_burn'))
            text.append('| '+' | '.join(ns)+' |')
        delta=[r['delta_versus_ppo'] for r in rows if r['band']==b]
        rng=np.random.default_rng(20261118)
        sampled=rng.choice(np.asarray(delta),size=(10000,len(delta)),replace=True).mean(axis=1)
        lo,hi=np.quantile(sampled,[.025,.975])
        band_rows=[v for v in rows if v['band']==b]
        no_return=sum(v['baseline_deliveries_total']==0 for v in band_rows)
        no_reject=sum(v['candidate_rejections_total']==0 for v in band_rows)
        text+=['',f"对纯 PPO 为 {len(wins[b])} 胜、{sum(d==0 for d in delta)} 平、{sum(d>0 for d in delta)} 负。平均配对差为 {mean(delta):+.2f} 格，按场景配对重采样的 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。三次重复均无成功回令的场景有 {no_return} 个；三次重复均未触发拒绝的场景有 {no_reject} 个。",'']
    across=set.intersection(*(set(v) for v in wins.values()))
    text+=[f'六种设置均严格获胜的场景为 {len(across)}/50。','',
           f"冻结校验器为 `{ck['verifier']}`，SHA-256 为 `{ck['verifier_sha256']}`。该 50 种子面板用于过往 PPO 测评，本轮校验器训练和选择使用独立场景。"]
    (ROOT/'report.md').write_text('\n'.join(text)+'\n')
    atomic(ROOT/'audit/final.json',dict(complete=True,n_rows=len(runs),scene_profile_pairs=len(rows),
           strict_wins={str(k):len(v) for k,v in wins.items()},all_profiles_strict_scene_count=len(across),
           registered_criterion_met=len(across)==50,verifier=ck['verifier_sha256'],gate=GATE_SHA))


def publish_profile(b):
    if b not in PROFILES:raise ValueError(b)
    ck=read(MANIFEST)
    assert ck['registration']==digest(ROOT/'protocol.json')
    runs,rows,table,wins=profile(b,ck)
    assert len(runs)==600 and len(rows)==50
    out=ROOT/'formal'/'profile_reports'
    out.mkdir(exist_ok=True)
    write_csv(out/f'profile_{b}.csv',table)
    delta=np.array([z['delta_versus_ppo'] for z in rows])
    sampled=np.random.default_rng(20261118).choice(delta,size=(10000,50),replace=True).mean(axis=1)
    atomic(out/f'profile_{b}.json',dict(seed_count=50,policy=ck['verifier_sha256'],rows=table,
           wins=len(wins),ties=int(np.sum(delta==0)),losses=int(np.sum(delta>0)),
           mean_delta=float(delta.mean()),paired_ci95=np.quantile(sampled,[.025,.975]).tolist()))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--publish',action='store_true')
    mode.add_argument('--profile',type=int,choices=PROFILES)
    args=parser.parse_args()
    if args.publish:publish()
    elif args.profile is not None:publish_profile(args.profile)
    else:completion()
