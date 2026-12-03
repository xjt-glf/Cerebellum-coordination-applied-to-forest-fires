"""Calibrate only the first decision using real terminal forks under the parent policy."""
import argparse
import numpy as np
import torch
from scipy.spatial.distance import cdist
from .core import ROOT
from .fit import restore
from .factored import regress
from .screen import STORE
from ..fire_gate.protocol import read, atomic, digest


def public_inputs(f):
    assert f['t']==0
    air=np.array([u[1:3] for u in f['U']]);crew=np.array([p[1:3] for p in f['P']])
    wind=np.array(f['wind'])
    return list(map(float,[*wind,air[:,0].mean()/100,air[:,1].mean()/100,
        np.std(air[:,0])/50,np.std(air[:,1])/50,cdist(air,crew).min()/100,
        cdist(air,crew).mean()/100,np.ptp(air@wind)/100,f['delay_prediction']['mean']/50]))


def fit(rows,ridge):
    x=np.array([r['x'] for r in rows]);center=x.mean(0);scale=x.std(0).clip(.15,None)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale));y=np.array([r['cost'][0]-r['cost'][1] for r in rows])
    coeff=regress(z,y,np.ones(len(x)),ridge)
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coeff.tolist())


def choose_head(head,x,base):
    z=np.r_[1.,(np.array(x)-head['center'])/head['scale']]
    gain=z@head['coef']
    if abs(gain)<=head['margin']:return base
    return 2 if gain>0 else 0


def train(source,name):
    dest=ROOT/'models'/f'{name}.pt';assert not dest.exists()
    folder=STORE/'policy_forks'/source;rows=[]
    for p in sorted(folder.glob('*_000.json')):
        r=read(p)
        if not (folder/f"replay_{r['seed']}_{r['band']}.json").is_file():continue
        if r['band']!=-1:continue
        f=read(STORE/'answers'/r['hash'])['observation']
        assert r['returns'][1] is None
        rows.append(dict(seed=r['seed'],x=public_inputs(f),cost=[r['returns'][a]['burn'] for a in [0,2]],
                         original=r['original'],snapshot=r['hash']))
    if len(rows)<12:raise ValueError('Opening comparison requires 12 independently replayed training scenes')
    seeds=sorted({r['seed'] for r in rows});trials=[]
    for ridge in [2.,12.,60.]:
        folds={s:fit([r for r in rows if r['seed']!=s],ridge) for s in seeds}
        for margin in [5.,20.,50.,float(1e6)]:
            diffs=[]
            for r in rows:
                a=choose_head(dict(folds[r['seed']],margin=margin),r['x'],r['original'])
                diffs.append(r['cost'][a//2]-r['cost'][r['original']//2])
            trials.append(dict(ridge=ridge,margin=margin,mean=float(np.mean(diffs)),losses=sum(v>0 for v in diffs),wins=sum(v<0 for v in diffs)))
    best=min(trials,key=lambda v:(v['mean'],v['losses']))
    ck=restore(source);ck['opening']=dict(fit(rows,best['ridge']),margin=best['margin'])
    torch.save(ck,dest);atomic(dest.with_suffix('.data.json'),rows)
    atomic(dest.with_suffix('.json'),dict(parent=source,scenes=seeds,loo=trials,selected=best,
        method='paired terminal intervention on first decision with identical frozen continuation',
        checkpoint=digest(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('name')
    o=ap.parse_args();train(o.source,o.name)
