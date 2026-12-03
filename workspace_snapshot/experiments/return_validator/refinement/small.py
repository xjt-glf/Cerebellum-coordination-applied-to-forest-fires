"""Prespecified small paired screens. A failed screen cannot start large-scale evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from .runtime import ROOT,configure,read,atomic,digest
from .features import encode
from .value import Policy,VERSION
from .collect import TRAIN,OLD
from .. import common,engine

PROFILES=(-1,0,1,2,3,4)
PANELS={'pilot':(tuple(range(18427101,18427105)),(0,)),
        'confirmation':(tuple(range(18427201,18427205)),(0,1))}


def register():
    allsets=[set(common.SEEDS),set(TRAIN+OLD)]+[set(s) for s,_ in PANELS.values()]
    assert sum(map(len,allsets))==len(set.union(*allsets))
    d=dict(registered_before_small_panel_results=True,frozen_gate=common.GATE_SHA,
       stage='large evaluation paused; only small comparisons are authorized until stability',
       training=list(TRAIN+OLD),retrospective_only=list(common.SEEDS),profiles=list(PROFILES),
       panels={k:dict(seeds=list(s),repeats=list(rs)) for k,(s,rs) in PANELS.items()},step_horizon=600,
       stability='Both disjoint panels independently must have no seed/profile with higher paired terminal burn averaged over the registered repeats, and a strict improvement on at least two distinct seeds in each panel. An all-adopt copy is not an improvement.',
       confirmation='open only after passing pilot; no expansion directly from pilot; no seed replacement',
       action='At successful return adopt as bare PPO by default; at most one return per episode may be rejected to fresh local RL for up to 20 steps. After that adopt every successful return.',
       old_formal_after_diagnosis='previously opened natural scenarios are now retrospective; do not use them for new held-out claims or train on their returns')
    p=ROOT/'small_protocol.json'
    if p.exists():assert read(p)==d
    else:atomic(p,d)


def rollout(job):
    panel,s,b,r,name=job;configure();engine.encode=encode
    d=ROOT/panel/f'{s}_{b}_{r}_{name}'
    if (d/'validated.json').exists():return
    if name=='accept':model=engine.accept_all;sha=common.GATE_SHA
    else:
        path=ROOT/'models'/f'{name}.npz';sha=digest(path)
        metadata=read(path.with_suffix('.json'))
        assert sha==metadata['sha256']
        if metadata.get('family')=='selective_deployment_value':
            from . import deployment_value,air_contrast
            engine.encode=air_contrast.encode
            model=deployment_value.Policy(path)
        elif metadata.get('family')=='selective_mission_option':
            from . import precision_option,geometry
            engine.encode=geometry.encode
            model=precision_option.Policy(path)
        elif metadata.get('family')=='public_unseen_opening':
            from . import unseen_opening
            engine.encode=unseen_opening.encode
            model=unseen_opening.Policy(path)
        elif metadata.get('family')=='supported_first_plan':
            from . import geometry,first_arrival
            engine.encode=geometry.encode
            model=first_arrival.Policy(path)
        elif metadata.get('family')=='arrival_shift_option':
            from . import geometry,arrival_shift
            engine.encode=geometry.encode
            model=arrival_shift.Policy(path)
        elif metadata.get('family')=='local_return_distribution':
            from . import geometry,local_value
            engine.encode=geometry.encode
            model=local_value.Policy(path)
        elif metadata.get('family')=='repeated_future_action_value':
            from . import geometry,future_value
            engine.encode=geometry.encode
            model=future_value.Policy(path)
        elif metadata.get('family')=='monotone_stopping_policy':
            from . import geometry,regime
            engine.encode=geometry.encode
            model=regime.Policy(path)
        elif 'calibration_passed' in metadata:
            from . import geometry,risk_policy
            engine.encode=geometry.encode
            model=risk_policy.Policy(path)
        else:model=Policy(path)
    z,events=engine.run(s,b,r,model,f'small_{panel}_{s}_{b}_{r}_{name}',d)
    assert z['rejected']<=(0 if name=='accept' else 1)
    atomic(d/'validated.json',dict(sha256=sha,steps=digest(d/'steps.json'),result=digest(d/'result.json')))


def run(panel,name,workers):
    register()
    if panel=='confirmation' and name!='accept':
        assert read(ROOT/'pilot'/f'{name}.json')['passed']
        assert read(ROOT/'models'/f'{name}.json').get('calibration_passed',True)
    ss,rs=PANELS[panel]
    jobs=[(panel,s,b,r,name) for s in ss for b in PROFILES for r in rs]
    with ProcessPoolExecutor(workers) as pool:list(pool.map(rollout,jobs))


def score(panel,name):
    ss,rs=PANELS[panel];summary=[];detail=[]
    for b in PROFILES:
        base=[];candidate=[];deltas=[]
        for s in ss:
            ds=[];vetoes=0
            for r in rs:
                a,c=[ROOT/panel/f'{s}_{b}_{r}_{arm}' for arm in ('accept',name)]
                for folder in (a,c):
                    check=read(folder/'validated.json')
                    assert check['steps']==digest(folder/'steps.json') and check['result']==digest(folder/'result.json')
                ref=read(a/'result.json');v=read(c/'result.json')
                assert ref['initial']==v['initial'] and ref['gate_sha256']==v['gate_sha256']==common.GATE_SHA
                if not v['rejected']:assert digest(a/'steps.json')==digest(c/'steps.json')
                base.append(ref);candidate.append(v);ds.append(v['burn']-ref['burn']);vetoes+=v['rejected']
            deltas.append(mean(ds));detail.append(dict(seed=s,band=b,delta=mean(ds),vetoes=vetoes))
        summary.append(dict(band=b,seeds=len(ss),repeats=len(rs),ppo_burn=mean(z['burn'] for z in base),
                verified_burn=mean(z['burn'] for z in candidate),delta=mean(deltas),
                win=sum(d<0 for d in deltas),tie=sum(d==0 for d in deltas),loss=sum(d>0 for d in deltas),
                vetoes=sum(z['rejected'] for z in candidate),coverage_delta=mean(z['coverage'] for z in candidate)-mean(z['coverage'] for z in base),
                exploration_delta=mean(z['exploration'] for z in candidate)-mean(z['exploration'] for z in base)))
    passed=not any(z['delta']>0 for z in detail) and len({z['seed'] for z in detail if z['delta']<0})>=2
    d=dict(stage=panel,version=name,sha256=digest(ROOT/'models'/f'{name}.npz'),passed=passed,profiles=summary,details=detail)
    atomic(ROOT/panel/f'{name}.json',d)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run','score']);p.add_argument('--panel',default='pilot',choices=PANELS)
    p.add_argument('--name',default=VERSION);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.mode=='register':register()
    if a.mode=='run':run(a.panel,a.name,a.workers)
    if a.mode=='score':print(score(a.panel,a.name))
