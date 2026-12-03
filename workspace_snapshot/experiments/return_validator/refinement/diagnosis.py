"""Restore one veto to adoption on a deterministic, previously observed trajectory."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
import json
import numpy as np
from .. import engine,common
from ..evaluate import frozen
from .runtime import ROOT,configure,read,atomic


def cases():
    episodes=[]
    for seed in common.SEEDS:
        for rep in range(3):
            d=common.ROOT/'formal'/f'{seed}_-1_{rep}'
            p=common.baseline(seed,-1,rep,'ranked1')
            vr=read(d/'result.json');ppo=read(p/'result.json')
            orders=[z for z in read(d/'decisions.json') if 'accept' in z]
            veto=[z for z in orders if not z['accept']]
            episodes.append(dict(seed=seed,rep=rep,burn=vr['burn'],ppo_burn=ppo['burn'],
                                 delta=vr['burn']-ppo['burn'],vetoes=len(veto),delivered=len(orders),
                                 first_arrival=veto[0]['arrival'] if veto else None,
                                 first_p=veto[0]['probability_accept'] if veto else None))
    assert len(episodes)==150
    ordered=sorted(episodes,key=lambda z:z['delta'])
    selected=ordered[-3:]+ordered[:2]
    atomic(ROOT/'diagnosis/natural_episodes.json',episodes)
    jobs=[]
    for row in selected:
        d=common.ROOT/'formal'/f"{row['seed']}_-1_{row['rep']}"
        vs=[z for z in read(d/'decisions.json') if z.get('accept')==0]
        for index in sorted({0,len(vs)-1}):
            jobs.append((row,index,vs[index]))
    return jobs


def probe(job):
    row,index,target=job
    s,r=row['seed'],row['rep']
    dest=ROOT/'diagnosis'/f"{s}_{r}_restore_{target['arrival']}"
    if (dest/'comparison.json').exists():return
    configure();_,original=frozen();hit=0
    def changed(x):
        nonlocal hit
        choice,info=original(x)
        if np.array_equal(target['x'],x):
            assert not choice and hit==0
            hit+=1
            return True,dict(info,diagnostic_override=True)
        return choice,info
    result,events=engine.run(s,-1,r,changed,f'diagnostic_{s}_{r}_{index}',dest)
    actual=[e for e in events if e.get('diagnostic_override')]
    assert hit==1 and len(actual)==1 and actual[0]['hash']==target['hash']
    previous=read(common.ROOT/'formal'/f'{s}_-1_{r}'/'steps.json')
    replay=read(dest/'steps.json')
    assert previous[:target['arrival']]==replay[:target['arrival']]
    answer=next(read(path) for loc in (common.STATION,common.PREVIOUS) if (path:=loc/'answers'/target['hash']).exists())
    atomic(dest/'comparison.json',dict(**row,request_t=target['t'],arrival=target['arrival'],elapsed=target['elapsed'],
           p_accept=target['probability_accept'],restored_burn=result['burn'],
           cells_saved_by_restoring=row['burn']-result['burn'],raw_order=answer['raw'],public_fire_count=len(target['public_arrival']['F']),
           later_veto_count=sum(e.get('accept')==0 and e['arrival']>target['arrival'] for e in events if 'accept' in e)))


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(probe,cases()))
