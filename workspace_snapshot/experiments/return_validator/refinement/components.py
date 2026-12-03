"""Paired UAV/crew interventions at three already-diagnosed early return states."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .. import engine,common
from ..evaluate import frozen
from .runtime import ROOT,configure,read,atomic


def component(job):
    s,r,mode=job
    base=common.ROOT/'formal'/f'{s}_-1_{r}'
    prior=read(base/'decisions.json')
    target=next(v for v in prior if v.get('accept')==0)
    d=ROOT/'diagnosis'/f'{s}_{r}_parts_{mode}'
    if (d/'comparison.json').exists():return
    configure();_,policy=frozen();hits=[]
    def choice(x):
        accept,info=policy(x)
        if np.array_equal(target['x'],x):return True,dict(info,component_probe=mode)
        return accept,info
    def edit(e,f,a,cmd,n,row):
        if not row.get('component_probe'):return
        assert row['hash']==target['hash'] and row['arrival']==target['arrival']
        hits.append(row['hash'])
        if mode in ('crew','neither'):cmd['uavs']=e.peek()['rl']
        if mode in ('air','neither'):cmd['people']=[]
    result,_=engine.run(s,-1,r,choice,f'parts_{s}_{r}_{mode}',d,edit)
    assert len(hits)==1 and read(base/'steps.json')[:target['arrival']]==read(d/'steps.json')[:target['arrival']]
    atomic(d/'comparison.json',dict(seed=s,rep=r,mode=mode,arrival=target['arrival'],burn=result['burn'],
                                    actual_veto_burn=read(base/'result.json')['burn']))


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(component,[(s,r,m) for s,r in ((19791761,0),(19715296,1),(19756088,1)) for m in ('neither','air','crew')]))
