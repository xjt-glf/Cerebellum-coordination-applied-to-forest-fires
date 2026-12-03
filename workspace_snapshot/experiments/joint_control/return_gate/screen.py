"""Paired full episodes. The planner only receives the immutable public request."""
import argparse
import hashlib
import json
import time
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .core import ROOT, new_env, state, perform, write_once
from .. import three_action_model as old_model
from ..fire_gate import planner
from ..fire_gate.protocol import digest, read, atomic
from ..wait_gate.common import BASE
from ...mac_gate.runtime import local_candidate

DEV = tuple(range(19241001,19241009))
ARMS = ('rl','h3','always','old','threshold','random','forced_local','forced_always')
STORE = ROOT/('sol' if os.environ.get('RETURN_GATE_PLANNER')=='sol' else 'live')
for name in ['answers','inbox','runs']:
    (STORE/name).mkdir(parents=True,exist_ok=True)


def obtain(frame,ticket):
    # Entire crew telemetry, approach geometry and mission progress are visible identically in all arms.
    public=planner.visible(frame); h=planner.key(public)
    answer=STORE/'answers'/h
    pending=STORE/'inbox'/ticket
    if not answer.exists():
        atomic(pending,dict(hash=h,observation=public))
        while not answer.exists():time.sleep(.1)
    a=read(answer)
    assert planner.key(a['observation'])==h and a['hash']==h
    if STORE.name=='sol':assert a['author_model']=='gpt-6.1-sol'
    pending.unlink(missing_ok=True)
    return h,a['plan']


def play(spec):
    seed,band,repeat,arm=spec
    root=STORE/'runs'/f'{seed}_{band}_{repeat}_{arm}'
    root.mkdir(exist_ok=True)
    if (root/'result.json').exists():return
    if arm in ('rl','h3'):
        # These arms never read the latency model or sample a policy action. The
        # simulator checks at every execute() that post-reset dynamics consume no RNG.
        # Reuse a physically run trajectory only within this planner/environment version.
        for finished in sorted(root.parent.glob(f'{seed}_*_*_{arm}/result.json')):
            origin=finished.parent
            if (origin/'reuse.json').exists():continue
            summary=read(finished)
            if summary['seed']!=seed or summary['arm']!=arm or summary['requests']!=0:continue
            for label in ['steps','decisions','requests','public','execution']:
                atomic(root/(label+'.json'),read(origin/(label+'.json')))
            atomic(root/'reuse.json',dict(origin=origin.name,steps_sha256=digest(origin/'steps.json'),
                reason='No service or action RNG in a pure local arm; identical scene initialization'))
            atomic(root/'result.json',dict(summary,band=band,repeat=repeat))
            return
    torch.set_num_threads(1)
    e=new_env(seed,band,repeat)
    initial=e.environment_initial_sha256
    original=None;parameters=None
    if arm=='old':
        original=old_model.Gate();original.load_state_dict(torch.load(BASE,map_location='cpu',weights_only=False)['model']);original.eval()
    elif arm not in ARMS:
        from .fit import restore
        parameters=restore(arm)
    draws=torch.Generator().manual_seed(seed+888+repeat*1_000_003)
    decisions=[];publics=[];requests=[]
    while e.env.w.t<600:
        t=e.env.w.t
        if arm in ('rl','h3'):
            order=local_candidate(e.env,e.high,'H' if arm=='h3' else 'R')
            e.execute(order,min(20,600-t),phase=arm)
            continue
        f=e.public();x=state(f);mask=[True,e.can_hold() and f['delay_prediction']['available'],f['delay_prediction']['available']]
        publics.append(f)
        prob=None;opening_input=None
        if arm=='forced_local':
            a=0
        elif arm in ('always','forced_always'):
            a=1 if mask[1] else (2 if mask[2] else 0)
        elif arm=='threshold':
            a=(1 if mask[1] else 2) if mask[2] and f['delay_prediction']['mean']<20 else 0
        elif arm=='old':
            with torch.no_grad():
                logits,_=original(torch.tensor(old_model.features(f))[None],torch.tensor([mask]))
                prob=logits.softmax(-1)[0]
                a=int(torch.multinomial(prob,1,generator=draws))
        elif arm=='random':
            # Two request branches together have probability 2/3, even when cold.
            prob=torch.tensor([1/3,4/9,2/9])
            if not mask[1]:prob[2]+=prob[1];prob[1]=0
            if not mask[2]:prob=torch.tensor([1.,0.,0.])
            a=int(torch.multinomial(prob,1,generator=draws))
        else:
            from .fit import choose
            if parameters.get('geometry'):
                from .geometry import features as geometry_features
                x=x+geometry_features(f)
            if parameters.get('crew_context'):
                from .crew import features as crew_features
                x=x+crew_features(f)
            if parameters.get('fleet'):
                from .fleet import features as fleet_features
                x=x+fleet_features(f)
            a,prob=choose(parameters,x,mask,draws)
            if t==0 and 'opening' in parameters and mask[2]:
                from .opening import public_inputs,choose_head
                opening_input=public_inputs(f)
                a=choose_head(parameters['opening'],opening_input,a)
                prob=torch.nn.functional.one_hot(torch.tensor(a),3).float()
        assert mask[a]
        before=len(e.execution_log)
        h=sample=plan=None
        if a:
            h,plan=obtain(f,f'{seed}_{band}_{repeat}_{arm}_{t}')
            sample=e.net.sample(f,f['delay_prediction'])
        timing=perform(e,f,a,plan,sample)
        decision=dict(t=t,end=e.env.w.t,action=a,x=x,mask=mask,
                      probabilities=prob.tolist() if prob is not None else None)
        decisions.append(decision)
        if opening_input is not None:decision['opening_input']=opening_input
        if parameters and parameters.get('fleet'):decision['state_family']='fleet'
        seg=e.execution_log[before:]
        if a==0:
            assert decision['end']==min(t+20,600)
            assert len(seg)==1 and seg[0]['source']=='local_rl'
        else:
            waiting=[v for v in seg if v['phase']=='waiting']
            assert sum(v['duration'] for v in waiting)==timing['wait']
            assert all(v['source']==('hold_existing' if a==1 else 'local_rl') for v in waiting)
            assert a!=1 or len(waiting)<=1
            assert all(v['duration']==min(20,t+timing['wait']-v['t']) for v in waiting if a==2)
            requests.append(dict(t=t,hash=h,sample=sample,choice=a,**timing))
    steps=e.fb.eval_steps
    assert len(steps)==600 and steps[-1]['burned']==e.previous_burn
    summary=dict(seed=seed,band=band,repeat=repeat,arm=arm,initial=initial,
        burn=e.previous_burn,initial_burn=e.initial_burn,coverage=np.mean([s['coverage'] for s in steps]),
        exploration=np.mean([s['exploration'] for s in steps]),requests=len(requests),adopted=e.adopted,
        policy_hash=digest(ROOT/'models'/f'{arm}.pt') if parameters is not None else (digest(BASE) if arm=='old' else arm))
    for name,data in [('steps',steps),('decisions',decisions),('requests',requests),('public',publics),
                      ('execution',e.execution_log),('result',summary)]:
        atomic(root/(name+'.json'),data)
    e.env.close()


def batch(specs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(play,specs))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',required=True);ap.add_argument('--bands',type=int,nargs='+',required=True)
    ap.add_argument('--arms',nargs='+',required=True);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--repeat',type=int,default=0)
    args=ap.parse_args()
    batch([(s,b,args.repeat,a) for s in args.seeds for b in args.bands for a in args.arms],args.workers)
