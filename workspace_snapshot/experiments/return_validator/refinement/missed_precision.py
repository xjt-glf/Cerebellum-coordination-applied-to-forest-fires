"""Pair every passed-over observable mission change in the ninth policy's eight-world test."""
from concurrent.futures import ProcessPoolExecutor
import cloudpickle
import torch

from . import precision_option as policy,precision_eval,geometry
from .runtime import ROOT,read,atomic,configure
from .future_pairs import reseed_after
from .. import engine,common
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state,restore_rng


def jobs():
    target=ROOT/precision_eval.FRESH
    specs=[]
    for d in sorted(target.glob(f'*_{policy.VERSION}/decisions.json')):
        run=read(d.parent/'result.json')
        for row in read(d):
            if row.get('eligible_mission_change') and row['accept']:
                specs.append((run['seed'],run['band'],run['repeat'],row['arrival'],row['hash']))
    return specs


def run_case(spec):
    s,b,r,t,h=spec;d=ROOT/'missed_precision'/f'{s}_{b}_{r}_{t}';d.mkdir(parents=True,exist_ok=True)
    if (d/'gains.json').exists():return
    configure();engine.encode=geometry.encode;torch.set_num_threads(1);e=new_env(s,b,r);gate=common.gate();saved=[]
    def capture(env,f,a,plan,n,row):
        if row['arrival']==t:
            assert row['hash']==h and policy.opportunity(row['x'])
            saved.append((cloudpickle.dumps((env,rng_state())),f,a,plan,n,row))
    try:
        while not saved and e.env.w.t<=t:
            engine.cycle(e,gate,engine.accept_all,f'miss_anchor_{s}_{b}_{r}',[],capture)
    finally:e.env.close()
    assert len(saved)==1
    blob,f,a,plan,n,row=saved[0]
    reference=read(ROOT/precision_eval.FRESH/f'{s}_{b}_{r}_accept/result.json')
    gains=[]
    for replicate in (0,1,2):
        burns=[]
        for adopt in (True,False):
            if replicate==0 and adopt:burns.append(reference['burn']);continue
            path=d/f'{replicate}_{int(adopt)}.json'
            if path.exists():burns.append(read(path)['burn']);continue
            env,st=cloudpickle.loads(blob);restore_rng(st)
            try:
                if replicate:reseed_after(env.net,t,replicate)
                engine.apply_return(env,f,a,plan,n,adopt)
                while env.env.w.t<600:engine.cycle(env,gate,engine.accept_all,f'miss_{s}_{b}_{r}_{t}_{replicate}_{int(adopt)}',[])
                assert len(env.fb.eval_steps)==600;burn=env.previous_burn
                atomic(path,dict(burn=burn));burns.append(burn)
            finally:env.env.close()
        gains.append(burns[0]-burns[1])
    atomic(d/'gains.json',dict(seed=s,band=b,repeat=r,arrival=t,hash=h,x=row['x'],gains=gains))


if __name__=='__main__':
    items=jobs()
    assert len(items)==10 and len({(s,b,r) for s,b,r,t,h in items})==10
    with ProcessPoolExecutor(6) as pool:list(pool.map(run_case,items))
