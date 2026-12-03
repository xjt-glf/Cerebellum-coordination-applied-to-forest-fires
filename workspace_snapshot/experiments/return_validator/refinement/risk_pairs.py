"""Collect exact terminal costs where the first value policy considers a veto plausible."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from . import collect,geometry
from .runtime import ROOT,configure,read,atomic
from .value import Policy,VERSION,predict
from .. import engine,common

NEW=tuple(range(18327301,18327325))
CALIB=NEW[-8:]
RISK=ROOT/'risk_training'
RISK.mkdir(exist_ok=True)
VETO_FLOOR=-5.


def raw_score(policy,x):
    mean,std,loss=predict(policy.bundle,np.asarray(x[:len(policy.bundle['center'])]))[0]
    return float(mean-policy.beta*std-policy.loss_cost*loss-policy.margin)


def job(spec):
    s,b=spec
    assert s not in common.SEEDS
    d=RISK/f'{s}_{b}';d.mkdir(exist_ok=True)
    if (d/'returns.json').exists():return
    configure();engine.encode=geometry.encode;torch.set_num_threads(1)
    import cloudpickle
    from ...mac_gate.runtime import rng_state,restore_rng
    old=Policy(ROOT/'models'/f'{VERSION}.npz')
    gate=common.gate()
    prior=ROOT/'training'/f'{s}_{b}'/'returns.json'
    cache={z['hash']:z for z in read(prior)} if prior.exists() else {}
    complete=read(d/'progress.json') if (d/'progress.json').exists() else []
    anchors=[]
    def arrived(e,f,a,cmd,duration,row):
        score=raw_score(old,row['x'])
        if score<=VETO_FLOOR:return
        ix=len(anchors);anchors.append((f,a,cmd,duration,row,score))
        if ix<len(complete) or row['hash'] in cache:return
        with (d/f'{ix}.private').open('wb') as out:cloudpickle.dump((e,rng_state()),out)
    ref,_=engine.run(s,b,0,engine.accept_all,f'risk_{s}_{b}',d/'reference',arrived)
    if prior.exists():assert ref['burn']==read(prior.parent/'reference/result.json')['burn']
    for i,(f,a,cmd,n,row,score) in enumerate(anchors):
        if i<len(complete):
            assert complete[i]['hash']==row['hash'] and complete[i]['x']==row['x']
            continue
        h=row['hash']
        if h in cache:
            assert cache[h]['x']==row['x'][:len(cache[h]['x'])] and ref['burn']==cache[h]['burn_if_adopt_all']
            burned=cache[h]['burn_if_only_veto']
        else:
            blob=d/f'{i}.private'
            with blob.open('rb') as src:e,state=cloudpickle.load(src)
            restore_rng(state)
            try:
                engine.apply_return(e,f,a,cmd,n,False)
                while e.env.w.t<600:engine.cycle(e,gate,engine.accept_all,f'risk_{s}_{b}_only{i}',[])
                burned=e.previous_burn
            finally:e.env.close()
        complete.append(dict(seed=s,band=b,arrival=row['arrival'],hash=h,x=row['x'],proposal_score=score,
                             gain=ref['burn']-burned,reference_burn=ref['burn'],branch_burn=burned))
        atomic(d/'progress.json',complete)
        (d/f'{i}.private').unlink(missing_ok=True)
    atomic(d/'returns.json',complete)


def jobs():
    extra=[(s,b) for i,s in enumerate(NEW) for b in (-1,i%5)]
    return extra+collect.cases()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);p.add_argument('--more',type=int,nargs='*');a=p.parse_args()
    specs=jobs() if a.more is None else [(s,b) for i,s in enumerate(a.more) for b in (-1,i%5)]
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(job,specs))
