"""Jointly model request value and the smaller difference between wait controllers."""
import argparse
import json
import numpy as np
import torch
from .core import ROOT, OLD_PANELS, FEATURES
from .geometry import NAMES, features
from .fit import gains
from ..fire_gate.protocol import read,atomic,digest


def load_rows():
    paths=[(p,'historical') for p in sorted((ROOT/'branches').glob('*.json'))]
    sol=ROOT/'sol'
    paths += [(p,'sol-local') for p in sorted((sol/'branches').glob('*.json'))]
    paths += [(p,'sol-policy') for p in sorted((sol/'policy_forks').glob('*/*.json')) if not p.name.startswith('replay_')]
    cache={};result=[];seen=set()
    for p,source in paths:
        r=read(p);h=r['hash']
        if h not in cache:
            roots=[sol,ROOT/'live',*[d/'test' for d in OLD_PANELS]]
            location=next((d/'answers'/h for d in roots if (d/'answers'/h).is_file()),None)
            if location is None:raise ValueError(f'Missing order observation {h}')
            cache[h]=features(read(location)['observation'])
        cost=[v['burn'] if v else None for v in r['returns']]
        cov=[v['coverage'] if v else None for v in r['returns']]
        ident=(r['seed'],h,tuple(r['x']),tuple(cost),source)
        if ident in seen:continue
        seen.add(ident)
        result.append(dict(seed=r['seed'],t=r['t'],band=r['band'],source=source,hash=h,x=r['x']+cache[h],cost=cost,cov=cov,
                           continuation=r.get('continuation','local')))
    return result


def regress(z,y,w,ridge):
    # Separate regularizers on request (high variance) and wait contrast (often zero).
    reg=np.eye(z.shape[1])*ridge;reg[0,0]=.2
    a=w.copy()
    for _ in range(6):
        fit=np.linalg.solve(z.T@(a[:,None]*z)+reg,z.T@(a*y))
        a=w*np.minimum(1.,60./np.maximum(abs(y-z@fit),1e-6))
    return fit


def fit(rows,ridge,extra):
    x=np.array([r['x'] if extra else r['x'][:len(FEATURES)] for r in rows])
    center=x.mean(0);scale=x.std(0).clip(.2,None);z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    w=np.array([{'historical':1.,'sol-local':3.,'sol-policy':5.}[r['source']] for r in rows])
    cost=np.array([[np.nan if v is None else v for v in r['cost']] for r in rows])
    cov=np.array([[np.nan if v is None else v for v in r['cov']] for r in rows])
    # Coverage acts as a small secondary cost; the primary scale remains one cell.
    scores=cost[:,0,None]-cost[:,1:]+15*(cov[:,1:]-cov[:,0,None])
    req=regress(z,np.nanmean(scores,axis=1),w,ridge)
    legal=np.isfinite(scores).all(1)
    delta=regress(z[legal],(scores[legal,0]-scores[legal,1])/2,w[legal],ridge*3)
    return dict(features=(FEATURES+NAMES if extra else FEATURES),center=center.tolist(),scale=scale.tolist(),
                coef=np.stack([req+delta,req-delta]).tolist(),geometry=extra)


def train(name):
    records=load_rows()
    target=ROOT/'models'/f'{name}.pt'
    assert not target.exists()
    solseeds=sorted({r['seed'] for r in records if r['source'].startswith('sol')})
    if len(solseeds)<3:raise ValueError('Need at least three Sol training scenes')
    candidates=[]
    for extra in (True,False):
        for ridge in (20.,80.,240.):
            scores=[]
            for s in solseeds:
                model=fit([r for r in records if r['seed']!=s],ridge,extra)
                for r in records:
                    if r['seed']!=s:continue
                    g=gains(model,r['x'] if extra else r['x'][:len(FEATURES)])
                    g[[i for i,v in enumerate(r['cost']) if v is None]]=-1e9
                    scores.append((s,g,r['cost']))
            for margin in (0,5,12):
                grouped={}
                for s,g,c in scores:
                    a=int(np.argmax(g-[0,margin,margin]));grouped.setdefault(s,[]).append(c[a]-c[0])
                candidates.append(dict(extra=extra,ridge=ridge,margin=margin,
                    cv_cells=float(np.mean([np.mean(v) for v in grouped.values()]))))
    best=min(candidates,key=lambda c:c['cv_cells'])
    params=fit(records,best['ridge'],best['extra']);params['margin']=best['margin']
    torch.save(params,target)
    atomic(target.with_suffix('.data.json'),records)
    atomic(target.with_suffix('.json'),dict(method='paired policy improvement with shared request value, regularized wait contrast and Sol-scene cross fitting',
        train_count=len(records),source_counts={s:sum(r['source']==s for r in records) for s in sorted({r['source'] for r in records})},
        sol_scenes=solseeds,selected=best,candidates=candidates,checkpoint=digest(target)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('version');args=ap.parse_args();train(args.version)
