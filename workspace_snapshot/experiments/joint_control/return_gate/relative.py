"""Conservative Monte Carlo policy improvement around the always-request policy."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from .core import ROOT, FEATURES
from .geometry import NAMES, features
from .screen import STORE
from .factored import regress
from ..fire_gate.protocol import read, atomic, digest


def dataset():
    folder=STORE/'policy_forks'/'always'
    rows=[]
    for p in sorted(folder.glob('*.json')):
        if p.name.startswith('replay_'):continue
        d=read(p)
        # Include only roll-ins for which every factual branch reproduced the terminal outcome.
        if not (folder/f"replay_{d['seed']}_{d['band']}.json").exists():continue
        vals=d['returns'];base=d['original']
        assert base==(1 if vals[1] is not None else 2)
        x=d['x']+features(read(STORE/'answers'/d['hash'])['observation'])
        cost=[v['burn'] if v is not None else None for v in vals]
        rows.append(dict(seed=d['seed'],band=d['band'],t=d['t'],x=x,cost=cost,base=base,
                         health=[v['coverage'] if v else None for v in vals],snapshot=d['hash']))
    return rows


def fit(rows,ridge):
    x=np.array([r['x'] for r in rows])
    center=x.mean(0);scale=x.std(0).clip(.20,None)
    z=np.column_stack((np.ones(len(rows)),(x-center)/scale))
    # Safe deviations from the reference. At cold start its legal action is QR.
    y=np.array([[r['cost'][r['base']]-r['cost'][a]
                +12*(r['health'][a]-r['health'][r['base']])
                if r['cost'][a] is not None else np.nan for a in [0,2]] for r in rows])
    coefs=[]
    for col in range(2):
        usable=np.array([col==0 or r['base']==1 for r in rows])
        coefs.append(regress(z[usable],y[usable,col],np.ones(usable.sum()),ridge).tolist())
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coefs)


def predict(ck,x,mask):
    if not mask[2]:return 0
    ref=1 if mask[1] else 2
    scores=[]
    for h in ck['relative_heads']:
        z=np.r_[1.,(np.array(x)-h['center'])/h['scale']]
        local,qr=np.array(h['coef'])@z
        scores.append([local,0.,qr if ref==1 else 0.])
    v=np.array(scores)
    conservative=v.mean(0)-ck['uncertainty_scale']*v.std(0)
    conservative[ref]=ck['reference_margin']
    conservative[~np.array(mask)]=-np.inf
    return int(np.argmax(conservative))


def model(rows,ridge):
    seeds=sorted({r['seed'] for r in rows})
    heads=[fit(rows,ridge)]
    heads.extend(fit([r for r in rows if r['seed']!=s],ridge) for s in seeds)
    return dict(relative_heads=heads,geometry=True,features=FEATURES+NAMES)


def train(name):
    dest=ROOT/'models'/f'{name}.pt'
    if dest.exists():raise ValueError('This model version is already frozen')
    rows=dataset();seeds=sorted({r['seed'] for r in rows})
    if len(seeds)<4:raise ValueError('Need four independently replayed training roll-ins')
    trials=[]
    for ridge in [8.,32.,128.]:
        held={s:model([r for r in rows if r['seed']!=s],ridge) for s in seeds}
        for margin in [0.,3.,9.]:
            for unc in [0.,1.]:
                per=defaultdict(list)
                for r in rows:
                    ck=dict(held[r['seed']],reference_margin=margin,uncertainty_scale=unc)
                    a=predict(ck,r['x'],[c is not None for c in r['cost']])
                    diff=r['cost'][a]-r['cost'][r['base']]
                    # Bound the influence of extreme roll-ins and reward small strict improvements.
                    per[r['seed']].append(np.clip(diff,-100,100)+8*np.sign(diff))
                score=float(np.mean([np.mean(v) for v in per.values()]))
                trials.append(dict(ridge=ridge,reference_margin=margin,uncertainty_scale=unc,cv_cost=score))
    best=min(trials,key=lambda v:v['cv_cost'])
    ck=dict(model(rows,best['ridge']),reference_margin=best['reference_margin'],uncertainty_scale=best['uncertainty_scale'])
    torch.save(ck,dest)
    atomic(dest.with_suffix('.data.json'),rows)
    atomic(dest.with_suffix('.json'),dict(training_scenes=seeds,states=len(rows),selected=best,cv=trials,
        method='MC one-step policy improvement around always request; every branch follows the same always-request policy to 600',checkpoint=digest(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');train(ap.parse_args().name)
