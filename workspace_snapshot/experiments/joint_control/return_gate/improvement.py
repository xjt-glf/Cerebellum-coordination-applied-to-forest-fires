"""Three terminal forks with a matched learned continuation and explicit planning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import cloudpickle
import numpy as np
import torch
from .core import ROOT, new_env, perform, state, write_once
from .screen import STORE, obtain
from .fit import choose, restore
from ..fire_gate.planner import key, visible
from ...mac_gate.runtime import restore_rng, rng_state


def legal(e,f):
    available=f['delay_prediction']['available']
    return [True,available and e.can_hold(),available]


def step(e,f,a,ticket):
    if a:
        h,p=obtain(f,ticket)
        sample=e.net.sample(f,f['delay_prediction'])
    else:
        h=p=sample=None
    tm=perform(e,f,a,p,sample)
    return dict(t=f['t'],action=a,hash=h,sample=sample,tm=tm)


def collect(spec):
    seed,band,version,*custom=spec
    torch.set_num_threads(1)
    params=None if version=='always' else restore(version)
    assert params is None or not params.get('sample')
    def select(obs,mask):
        if params is None:
            return 1 if mask[1] else (2 if mask[2] else 0)
        x=state(obs)
        if params.get('geometry'):
            from .geometry import features
            x+=features(obs)
        if params.get('crew_context'):
            from .crew import features as crew_features
            x+=crew_features(obs)
        if params.get('fleet'):
            from .fleet import features as fleet_features
            x+=fleet_features(obs)
        return choose(params,x,mask)[0]
    target=STORE/'policy_forks'/version;target.mkdir(parents=True,exist_ok=True)
    e=new_env(seed,band)
    cuts=custom[0] if custom else [0,105,230,365]
    idx=0;anchor_checks=[]
    while e.env.w.t<600:
        f=e.public();t=f['t'];mask=legal(e,f)
        original=select(f,mask)
        if idx<len(cuts) and t>=cuts[idx] and mask[2]:
            idx+=1
            dest=target/f'{seed}_{band}_{t:03d}.json'
            if not dest.exists():
                snapshot=cloudpickle.dumps(e);rng=rng_state()
                ret=[];branches=[]
                for a in range(3):
                    if not mask[a]:
                        ret.append(None);branches.append([]);continue
                    sim=cloudpickle.loads(snapshot);restore_rng(rng)
                    events=[step(sim,f,a,f'pi_{version}_{seed}_{band}_{t}_{a}_{t}')]
                    while sim.env.w.t<600:
                        obs=sim.public()
                        chosen=select(obs,legal(sim,obs))
                        events.append(step(sim,obs,chosen,f'pi_{version}_{seed}_{band}_{t}_{a}_{obs["t"]}'))
                    ret.append(dict(burn=sim.previous_burn,coverage=np.mean([v['coverage'] for v in sim.fb.eval_steps])))
                    branches.append(events)
                    sim.env.close()
                restore_rng(rng)
                assert not mask[1] or branches[1][0]['hash']==branches[2][0]['hash']
                assert not mask[1] or branches[1][0]['sample']==branches[2][0]['sample']
                write_once(dest,dict(seed=seed,band=band,t=t,hash=key(visible(f)),x=state(f),returns=ret,
                                     original=original,continuation=version,events=branches))
            from ..fire_gate.protocol import read
            anchor_checks.append(read(dest)['returns'][original]['burn'])
        step(e,f,original,f'pi_base_{version}_{seed}_{band}_{t}')
    assert all(b==e.previous_burn for b in anchor_checks)
    write_once(target/f'replay_{seed}_{band}.json',dict(seed=seed,band=band,matched=len(anchor_checks),burn=e.previous_burn))
    e.env.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('version');ap.add_argument('--batch',type=int,default=0)
    ap.add_argument('--natural',action='store_true');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--cold-panel',action='store_true');ap.add_argument('--count',type=int,default=12)
    args=ap.parse_args()
    specs=[(19143001+i+4*args.batch,b,args.version) for i,b in enumerate(([0,4,1,3],[2,4,0,3])[args.batch%2])]
    if args.natural:specs=[(19144001+i+4*args.batch,-1,args.version) for i in range(4)]
    if args.cold_panel:
        specs=[(19147001+i,-1 if args.natural else 4,args.version,[0])
               for i in range(args.batch*args.count,(args.batch+1)*args.count)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(collect,specs))
