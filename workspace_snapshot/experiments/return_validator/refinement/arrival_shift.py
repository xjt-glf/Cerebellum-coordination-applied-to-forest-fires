"""Measure and learn the value of vetoing a stale repositioning order on new public fire."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import cloudpickle
import numpy as np
import torch

from . import future_value as prior, regime
from .future_pairs import reseed_after
from .risk_pairs import RISK,raw_score
from .runtime import ROOT,configure,read,atomic,digest
from .value import Policy as ParentPolicy
from .. import common,engine
from . import geometry
from ...mac_gate.runtime import rng_state,restore_rng

OUT=ROOT/'shift_training'
VERSION='arrival_shift_value_v6'
J={k:geometry.NAMES.index(k) for k in ['inherited_work','contain','fire_absent_now','fire_absent_at_request',
    'goal_to_current_fire','overlap_with_old_goal','share_interrupted','travel_to_requested_goal','crew_goal_distance_spread']}


def relevant(x):
    return (round(x[2]*600)<=240 and x[J['inherited_work']]>=.3 and x[J['contain']]<=.3 and
            x[J['fire_absent_now']]==0 and x[J['fire_absent_at_request']]>0)


def specs():
    out=[]
    for s,b in prior.COHORT:
        reference=read(RISK/f'{s}_{b}'/'reference/decisions.json')
        for row in reference:
            if row.get('accept')==1 and relevant(row['x']):out.append((s,b,row['arrival']))
    return out


def record(job, destination=None, predicate=None):
    destination=OUT if destination is None else destination
    predicate=relevant if predicate is None else predicate
    s,b,t=job;d=destination/f'{s}_{b}_{t}';d.mkdir(parents=True,exist_ok=True)
    if (d/'pair.json').exists():return
    staged=ROOT/'future_training'/f'{s}_{b}'/'returns.json'
    repeated=next((z for z in read(staged) if z['arrival']==t),None)
    prior_full=ROOT/'training'/f'{s}_{b}'/'returns.json'
    nominal=next((z for z in read(prior_full) if z['arrival']==t),None) if prior_full.exists() else None
    ref=read(RISK/f'{s}_{b}'/'reference/result.json')
    q=next(z for z in read(RISK/f'{s}_{b}'/'reference/decisions.json') if z.get('arrival')==t)
    assert predicate(q['x'])
    if repeated:
        assert q['hash']==repeated['hash'];gains=repeated['gains']
    else:
        configure();engine.encode=geometry.encode;torch.set_num_threads(1)
        cached=[]
        def capture(e,f,a,cmd,n,row):
            if row['arrival']==t:
                assert row['hash']==q['hash'] and row['x']==q['x']
                cached.append((cloudpickle.dumps((e,rng_state())),f,a,cmd,n))
        z,_=engine.run(s,b,0,engine.accept_all,f'shift_anchor_{s}_{b}_{t}',None,capture)
        assert len(cached)==1 and z['burn']==ref['burn']
        blob,f,a,cmd,n=cached[0];gate=common.gate()
        gains=[]
        for salt in (0,1,2):
            burns=[]
            for adopt in (True,False):
                if salt==0 and adopt:burns.append(ref['burn']);continue
                if salt==0 and nominal:
                    assert nominal['hash']==q['hash'] and nominal['burn_if_adopt_all']==ref['burn']
                    burns.append(nominal['burn_if_only_veto']);continue
                done=d/f'{salt}_{int(adopt)}.json'
                if done.exists():burns.append(read(done)['burn']);continue
                e,st=cloudpickle.loads(blob);restore_rng(st)
                try:
                    if salt:reseed_after(e.net,t,salt)
                    engine.apply_return(e,f,a,cmd,n,adopt)
                    while e.env.w.t<600:
                        engine.cycle(e,gate,engine.accept_all,f'shift_{s}_{b}_{t}_{salt}_{int(adopt)}',[])
                    assert len(e.fb.eval_steps)==600
                    burn=e.previous_burn;atomic(done,dict(burn=burn));burns.append(burn)
                finally:e.env.close()
            gains.append(burns[0]-burns[1])
    atomic(d/'pair.json',dict(seed=s,band=b,arrival=t,hash=q['hash'],x=q['x'],gains=gains))


def fit():
    # Depth-one robust value partitions chosen on measured paired rewards, conditional on public mismatch.
    # Value outside an eligible leaf is the accept-all reference (zero incremental return).
    cases=[read(OUT/f'{s}_{b}_{t}'/'pair.json') for s,b,t in specs()]
    base=ParentPolicy(prior.PARENT_FILE)
    fields=[('proposal',-1),('inherited_work',J['inherited_work']),('goal_to_current_fire',J['goal_to_current_fire']),
            ('overlap_with_old_goal',J['overlap_with_old_goal']),('share_interrupted',J['share_interrupted']),
            ('travel_to_requested_goal',J['travel_to_requested_goal']),('elapsed',0)]
    field_thresholds=[[(-10.),(-5.),0.,5.],[.5,.7,.9],[.15,.3,.5],[.4,.7,.9],[.1,.4,.7],[.14,.25,.45]]
    for z in cases:z['proposal']=raw_score(base,z['x'])
    options=[]
    for (field,k),thresholds in zip(fields,field_thresholds):
        for threshold in thresholds:
            for sign in (-1,1):
                chosen=[z for z in cases if sign*((z['x'][k] if k>=0 else z['proposal'])-threshold)>=0]
                worlds={z['seed'] for z in chosen}
                if len(worlds)<3:continue
                gs=np.array([z['gains'] for z in chosen])
                worst=gs.min(axis=1); downside=np.maximum(-gs,0).mean(axis=1)
                means=np.array([np.mean([np.mean(z['gains']) for z in chosen if z['seed']==s]) for s in worlds])
                stable=sum(worst>0);strict_harm=sum(worst<0)
                if stable<3:continue
                # Count worst-future failures, including a leave-one-world-out robustness penalty.
                conservative=min(np.delete(means,i).mean() for i in range(len(means)))-downside.mean()
                rank=(strict_harm==0,-strict_harm,conservative*len(worlds)**.5,stable)
                options.append((rank,field,k,threshold,sign,chosen))
    if not options:raise ValueError('No supported profitable return regime')
    _,field,k,threshold,sign,chosen=max(options,key=lambda v:v[0])
    p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,parameters=[k,threshold,sign])
    atomic(p.with_suffix('.json'),dict(version=VERSION,family='arrival_shift_option',sha256=digest(p),
            incumbent=digest(prior.REGIME_FILE),parent=digest(prior.PARENT_FILE),field=field,threshold=threshold,
            sign=sign,training_cases=len(cases),cases=[{a:z[a] for a in ('seed','band','arrival','gains')} for z in chosen],
            calibration_passed=False,calibration_state='pending'))


class Policy:
    def __init__(self,path):
        m=read(path.with_suffix('.json'))
        assert m['incumbent']==digest(prior.REGIME_FILE) and m['parent']==digest(prior.PARENT_FILE)
        with np.load(path,allow_pickle=False) as z:k,self.threshold,self.sign=z['parameters']
        self.k=int(k);self.base=ParentPolicy(prior.PARENT_FILE);self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        g=raw_score(self.base,x)
        chosen=relevant(x) and self.sign*((x[self.k] if self.k>=0 else g)-self.threshold)>=0
        veto=bool(chosen or regime.should_veto(x,g,prior.incumbent()))
        self.used=veto
        return not veto,dict(probability_accept=float(not veto),proposal_score=g,shift_option=bool(chosen),
                             veto_budget_remaining=int(not veto))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        with ProcessPoolExecutor(6) as pool:list(pool.map(record,specs()))
    elif sys.argv[1]=='fit':fit()
