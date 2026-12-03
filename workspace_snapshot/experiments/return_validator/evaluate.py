"""Select on development, then run exactly one frozen verifier on the registered panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from .common import ROOT,GATE_SHA,SEEDS,PREVIOUS,baseline,atomic,read,digest,gate
from .engine import run
from .model import Policy,load
from .train import DEV,PROFILES,batch
from .protocol import register

MANIFEST=ROOT/'formal/candidate.json'


def devjobs(name):
    # Each development scene sees original latency and one prespecified fixed band.
    return [(s,b,0,'dev',name,False) for i,s in enumerate(DEV) for b in (-1,i%5)]


def dev(name,workers):
    jobs=devjobs(name)
    missing=[]
    for s,b,r,stage,v,_ in jobs:
        if not (PREVIOUS/'runs'/f'{s}_{b}_{r}_ranked1/result.json').exists():
            missing.append((s,b,r,stage,'accept',False))
    batch(missing+jobs,workers)
    rows=[]
    for s,b,r,stage,v,_ in jobs:
        p=PREVIOUS/'runs'/f'{s}_{b}_{r}_ranked1/result.json'
        if not p.exists():p=ROOT/stage/f'{s}_{b}_{r}_accept/result.json'
        base=read(p);candidate=read(ROOT/stage/f'{s}_{b}_{r}_{v}/result.json')
        assert base['initial']==candidate['initial']
        rows.append(dict(seed=s,band=b,ppo_burn=base['burn'],burn=candidate['burn'],
                         delta=candidate['burn']-base['burn'],rejected=candidate['rejected']))
    scene_delta=[mean(v['delta'] for v in rows if v['seed']==s) for s in DEV]
    atomic(ROOT/'dev'/f'{name}.json',dict(candidate=name,checkpoint=digest(ROOT/'models'/f'{name}.pt'),
          seeds=list(DEV),rows=rows,strict_scene_wins=sum(d<0 for d in scene_delta),mean_delta=mean(scene_delta),
          strict_pair_wins=sum(v['delta']<0 for v in rows)))


def freeze(names):
    register()
    if MANIFEST.exists():raise ValueError('Verifier candidate already frozen')
    ranks=[]
    for v in names:
        d=read(ROOT/'dev'/f'{v}.json')
        assert d['checkpoint']==digest(ROOT/'models'/f'{v}.pt')
        ranks.append((d['strict_scene_wins'],-d['mean_delta'],v))
    v=max(ranks)[-1]
    root=ROOT/'models'
    from . import model,engine
    spec=dict(verifier=v,verifier_sha256=digest(root/f'{v}.pt'),frozen_ppo_sha256=gate().sha256,
              registration=digest(ROOT/'protocol.json'),selection=ranks,
              inference_source_sha256=digest(__import__('pathlib').Path(model.__file__)),
              engine_source_sha256=digest(__import__('pathlib').Path(engine.__file__)))
    atomic(MANIFEST,spec)


@lru_cache(maxsize=1)
def frozen():
    obj=read(MANIFEST)
    path=ROOT/'models'/f"{obj['verifier']}.pt"
    assert digest(path)==obj['verifier_sha256'] and GATE_SHA==obj['frozen_ppo_sha256']
    assert obj['registration']==digest(ROOT/'protocol.json')
    from . import model,engine
    from pathlib import Path
    assert digest(Path(model.__file__))==obj['inference_source_sha256']
    assert digest(Path(engine.__file__))==obj['engine_source_sha256']
    return obj,Policy(load(path))


def evaluate(spec):
    s,b,r=spec
    args,policy=frozen()
    d=ROOT/'formal'/f'{s}_{b}_{r}'
    if (d/'complete.json').exists():
        assert read(d/'complete.json')==dict(checkpoint=args['verifier_sha256'],result=digest(d/'result.json'))
        return
    run(s,b,r,policy,f'formal_{s}_{b}_{r}',d)
    atomic(d/'complete.json',dict(checkpoint=args['verifier_sha256'],result=digest(d/'result.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','freeze','formal'])
    p.add_argument('names',nargs='*');p.add_argument('--workers',type=int,default=6)
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=50);a=p.parse_args()
    if a.mode=='dev':
        for n in a.names:dev(n,a.workers)
    elif a.mode=='freeze':freeze(a.names)
    else:
        seeds=SEEDS[a.start:a.end]
        # Finish the original panel first; its three control arms already exist.
        # Only scheduling order changes. Each job retains its registered streams.
        jobs=[(s,-1,r) for s in seeds for r in range(3)]
        jobs.extend((s,b,r) for s in seeds for b in PROFILES if b!=-1 for r in range(3))
        with ProcessPoolExecutor(a.workers) as pool:
            for _ in pool.map(evaluate,jobs):pass
