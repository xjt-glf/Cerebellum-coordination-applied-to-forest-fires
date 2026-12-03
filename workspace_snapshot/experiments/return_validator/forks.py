"""Paired interventions at actual return states, with complete common-stream continuations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import cloudpickle
from .common import ROOT,PREVIOUS,SEEDS,atomic,read,gate
from .engine import run,cycle,apply_return,accept_all
from ..mac_gate.runtime import rng_state,restore_rng


def collect(job):
    seed, band, kind=job
    assert seed not in SEEDS
    tag=f'fork_{seed}_{band}_{kind}'
    folder=ROOT/'train'/tag
    folder.mkdir(exist_ok=True)
    if (folder/'forks.json').exists():return
    policy=gate()
    pairs=read(folder/'progress.json') if (folder/'progress.json').exists() else []
    checkpoints=[]
    last=-100
    def branch(e,f,a,plan,duration,row):
        nonlocal last
        t=e.env.w.t
        if t>=570 or t-last<(85 if kind=='local' else 155):return
        last=t
        checkpoints.append((cloudpickle.dumps(e),rng_state(),f,a,plan,duration,dict(row)))
    ref, _ = run(seed,band,0,accept_all,tag+'_base',folder/'reference',branch)
    old=PREVIOUS/'runs'/f'{seed}_{band}_0_ranked1'
    if (old/'result.json').exists():
        assert read(old/'steps.json')==read(folder/'reference/steps.json')
        old_req = [(r['t'],r['hash'],r['sample']) for r in read(old/'requests.json')]
        new_req = [(r['t'],r['hash'],r['sample']) for r in read(folder/'reference/decisions.json') if r['gate']]
        assert old_req==new_req
    assert len(pairs)<=len(checkpoints)
    for idx,(encoded,random_state,f,a,plan,n,row) in enumerate(checkpoints):
        if idx<len(pairs):
            saved=pairs[idx]
            assert (saved['t'],saved['hash'],saved['x'])==(row['arrival'],row['hash'],row['x'])
            continue
        burns=[]
        for accept in (False,True):
            if kind=='policy' and accept:
                burns.append(ref['burn'])
                continue
            e=cloudpickle.loads(encoded)
            restore_rng(random_state)
            try:
                apply_return(e,f,a,plan,n,accept)
                if kind=='local':
                    e.background(600-e.env.w.t)
                else:
                    while e.env.w.t<600:
                        cycle(e,policy,accept_all,tag+f"_from{row['arrival']}",[])
                assert len(e.fb.eval_steps)==600
                burns.append(e.previous_burn)
            finally:e.env.close()
        pairs.append(dict(seed=seed,band=band,kind=kind,t=row['arrival'],elapsed=row['elapsed'],
                          hash=row['hash'],x=row['x'],burn_reject=burns[0],burn_accept=burns[1]))
        atomic(folder/'progress.json',pairs)
    atomic(folder/'forks.json',pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['local','policy']);p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    if args.kind=='local':
        jobs=[(s,b,'local') for s in range(19241001,19241009) for b in (-1,0,1,2,3,4)]
    else:
        jobs=[(s,b,'policy') for s in range(19241001,19241009) for b in (-1,(s-19241001)%5)]
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(collect,jobs):pass
