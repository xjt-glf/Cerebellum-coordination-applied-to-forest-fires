"""Replay every real intervention in a fixed panel, including harmful or neutral ones."""
from concurrent.futures import ProcessPoolExecutor
import sys
import cloudpickle
import torch
from . import sensing_eval,air_contrast
from .runtime import ROOT,read,atomic,configure
from .future_pairs import reseed_after
from .. import engine,common
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state,restore_rng

OUT=sensing_eval.STORE/'receipt_audit'


def jobs():
    panel=ROOT/sensing_eval.PANEL
    specs=[]
    for p in panel.glob(f'*_{sensing_eval.policy.VERSION}/validated.json'):
        q=read(p.parent/'result.json')
        if q['rejected']:
            rows=[r for r in read(p.parent/'decisions.json') if r.get('accept')==0]
            assert len(rows)==1
            specs.append((q['seed'],q['band'],q['repeat'],rows[0]['arrival'],rows[0]['hash']))
    return sorted(specs)


def run(spec):
    s,b,r,t,h=spec
    path=OUT/f'{s}_{b}_{r}_{t}'
    path.mkdir(parents=True,exist_ok=True)
    if (path/'comparison.json').exists():return
    configure();engine.encode=air_contrast.encode;torch.set_num_threads(1)
    e=new_env(s,b,r);gate=common.gate();saved=[]
    def capture(env,f,a,cmd,n,row):
        if row['arrival']==t:
            assert row['hash']==h
            saved.append((cloudpickle.dumps((env,rng_state())),f,a,cmd,n))
            fields=('t','F','U','P','progress')
            now=env.peek()
            atomic(path/'orders.json',dict(hash=h,request={k:f[k] for k in fields},arrival={k:now[k] for k in fields},
                 local_air=now['rl'],delivered=cmd,air_contrast=air_contrast.signals(now,cmd).tolist()))
    try:
        while not saved and e.env.w.t<=t:engine.cycle(e,gate,engine.accept_all,f'actual_anchor_{s}_{b}_{r}',[],capture)
    finally:e.env.close()
    assert len(saved)==1
    blob,frame,action,cmd,n=saved[0]
    panel=ROOT/sensing_eval.PANEL
    original=[]
    for arm in ('accept',sensing_eval.policy.VERSION):
        original.append(read(panel/f'{s}_{b}_{r}_{arm}/result.json')['burn'])
    gains=[original[0]-original[1]]
    for salt in (1,2):
        burns=[]
        for accept in (True,False):
            fpath=path/f'{salt}_{int(accept)}.json'
            if not fpath.exists():
                env,st=cloudpickle.loads(blob)
                try:
                    restore_rng(st);reseed_after(env.net,t,salt)
                    engine.apply_return(env,frame,action,cmd,n,accept)
                    while env.env.w.t<600:
                        engine.cycle(env,gate,engine.accept_all,f'actual_veto_{s}_{b}_{r}_{t}_{salt}_{int(accept)}',[])
                    assert len(env.fb.eval_steps)==600
                    atomic(fpath,dict(burn=env.previous_burn))
                finally:env.env.close()
            burns.append(read(fpath)['burn'])
        gains.append(burns[0]-burns[1])
    atomic(path/'comparison.json',dict(seed=s,band=b,repeat=r,arrival=t,hash=h,gains=gains,
                                      original_adopt=original[0],original_veto=original[1]))


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,jobs()))
