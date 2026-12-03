"""Measure the terminal value of one veto with exactly the deployment continuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import cloudpickle
import torch
from .. import engine,common
from ...mac_gate.runtime import rng_state,restore_rng
from .runtime import ROOT,configure,read,atomic
from .features import encode

TRAIN=tuple(range(18327101,18327113))
OLD=tuple(range(19241001,19241009))


def cases():
    # All held-out wildfire worlds are disjoint from both training sets.
    return [(s,b) for i,s in enumerate(TRAIN) for b in (-1,i%5)]+[(s,b) for i,s in enumerate(OLD) for b in (-1,i%5)]


def collect(job):
    s,b=job
    assert s not in common.SEEDS
    dest=ROOT/'training'/f'{s}_{b}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'returns.json').exists():return
    configure();engine.encode=encode;torch.set_num_threads(1)
    saved=read(dest/'progress.json') if (dest/'progress.json').exists() else []
    # Past measurements used exactly one veto and subsequently adopted every return.
    prior=common.ROOT/'train'/f'fork_{s}_{b}_policy'/'forks.json'
    cache={r['hash']:r for r in read(prior)} if prior.exists() else {}
    policy=common.gate();anchors=[]
    def snapshot(e,f,a,cmd,duration,row):
        # State blobs can be large. Spill only the anchors not previously measured.
        ix=len(anchors)
        anchors.append((f,a,cmd,duration,row))
        if ix<len(saved) or row['hash'] in cache:return
        blob=dest/f'return_{ix}.private'
        with blob.open('wb') as h:cloudpickle.dump((e,rng_state()),h)
    tag=f'train_{s}_{b}'
    original,_=engine.run(s,b,0,engine.accept_all,tag,dest/'reference',snapshot)
    assert len(saved)<=len(anchors)
    for ix,(f,a,cmd,n,row) in enumerate(anchors):
        blob=dest/f'return_{ix}.private'
        if ix<len(saved):
            assert saved[ix]['hash']==row['hash'] and saved[ix]['x']==row['x']
            blob.unlink(missing_ok=True);continue
        if row['hash'] in cache:
            c=cache[row['hash']]
            assert c['burn_accept']==original['burn'] and c['t']==row['arrival']
            burned=c['burn_reject']
        else:
            with blob.open('rb') as h:e,state=cloudpickle.load(h)
            restore_rng(state)
            try:
                engine.apply_return(e,f,a,cmd,n,False)
                while e.env.w.t<600:engine.cycle(e,policy,engine.accept_all,f'{tag}_only{ix}',[])
                assert len(e.fb.eval_steps)==600
                burned=e.previous_burn
            finally:e.env.close()
        saved.append(dict(seed=s,band=b,index=ix,hash=row['hash'],request_t=f['t'],arrival=row['arrival'],elapsed=row['elapsed'],
                          x=row['x'],burn_if_adopt_all=original['burn'],burn_if_only_veto=burned,
                          gain=original['burn']-burned))
        atomic(dest/'progress.json',saved)
        blob.unlink(missing_ok=True)
    atomic(dest/'returns.json',saved)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--extra',type=int,nargs='*');a=p.parse_args()
    jobs=cases() if a.extra is None else [(s,b) for i,s in enumerate(a.extra) for b in (-1,i%5)]
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(collect,jobs))
