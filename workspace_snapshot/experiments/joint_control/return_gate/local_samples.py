"""Collect query advantages where the frozen roll-in is pure local RL, across latency bands."""
import cloudpickle
import torch
from concurrent.futures import ProcessPoolExecutor
from .core import ROOT,new_env,perform,state,write_once
from .screen import obtain, STORE
from ...mac_gate.runtime import restore_rng,rng_state


def collect(spec):
    seed,band=spec
    torch.set_num_threads(1)
    e=new_env(seed,band)
    # Vary anchor phase across scenes, without looking at outcomes.
    ticks={20*((seed%3)+1),20*(8+seed%4),20*(17+seed%3)}
    while e.env.w.t<600:
        t=e.env.w.t;f=e.public()
        if t in ticks:
            target=(STORE if STORE.name=='sol' else ROOT)/'branches'/f'{seed}_rl{band}_{t:03}.json'
            if not target.exists():
                h,plan=obtain(f,f'anchor_{seed}_{band}_{t}')
                sample=e.net.sample(f,f['delay_prediction'])
                blob=cloudpickle.dumps(e);initial_rng=rng_state();ret=[]
                for a in [0,1,2]:
                    sim=cloudpickle.loads(blob);restore_rng(initial_rng)
                    perform(sim,f,a,plan,sample)
                    if sim.env.w.t<600:sim.background(600-sim.env.w.t)
                    ret.append(dict(burn=sim.previous_burn,coverage=sum(v['coverage'] for v in sim.fb.eval_steps)/600))
                    sim.env.close()
                restore_rng(initial_rng)
                write_once(target,dict(seed=seed,arm='rl',band=band,t=t,x=state(f),hash=h,returns=ret))
        perform(e,f,0)
    e.env.close()


if __name__=='__main__':
    seeds=range(19141001,19141009)
    specs=[(s,(i+b)%5) for b in [0,2] for i,s in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(collect,specs))
