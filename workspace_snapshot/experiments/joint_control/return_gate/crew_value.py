"""Nonlinear fitted Monte Carlo values using measured alternatives on identical snapshots."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from .core import ROOT, OLD_PANELS, FEATURES
from .factored import load_rows
from .crew import features, NAMES as CREW
from .geometry import NAMES as GEOMETRY
from ..fire_gate.protocol import read, atomic, digest


def examples():
    rows=load_rows();extra={}
    for r in rows:
        h=r['hash']
        if h not in extra:
            roots=[ROOT/'sol',ROOT/'live',*[d/'test' for d in OLD_PANELS]]
            f=next(d/'answers'/h for d in roots if (d/'answers'/h).is_file())
            extra[h]=features(read(f)['observation'])
        r['x']=r['x']+extra[h]
    return rows


def context(continuation):
    return [continuation=='local',continuation=='early',continuation=='always']


def fit(rows,key):
    torch.manual_seed(key);torch.set_num_threads(1)
    x=np.array([r['x'] for r in rows]);center=x.mean(0);scale=x.std(0).clip(.16,None)
    z=np.column_stack((np.clip((x-center)/scale,-4,4),[context(r['continuation']) for r in rows]))
    z=torch.tensor(z,dtype=torch.float32)
    y=torch.tensor([[float('nan') if c is None else (r['cost'][0]-c+
        12*(v-r['cov'][0]))/50 for c,v in zip(r['cost'],r['cov'])] for r in rows],dtype=torch.float32)
    left,right=[0,0,1],[1,2,2]
    delta=y[:,right]-y[:,left];mask=delta.isfinite();delta=delta.nan_to_num()
    count=defaultdict(int)
    for r in rows:count[r['seed']]+=1
    weights=torch.tensor([{'historical':.4,'sol-policy':1.4,'sol-local':1.}[r['source']]
                           /count[r['seed']]**.5 for r in rows])[:,None]*mask
    net=nn.Sequential(nn.Linear(z.shape[1],32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,3))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.015)
    for _ in range(100):
        q=net(z);g=q[:,right]-q[:,left]
        error=nn.functional.smooth_l1_loss(g,delta,reduction='none',beta=.6)
        rank=torch.nn.functional.softplus(-g*delta.sign())*(delta.abs()>.12)
        loss=((error+.12*rank)*weights).sum()/weights.sum()
        optimizer.zero_grad();loss.backward();optimizer.step()
    linears=[m for m in net if isinstance(m,nn.Linear)]
    return dict(center=center.tolist(),scale=scale.tolist(),
                layers=[(m.weight.detach().tolist(),m.bias.detach().tolist()) for m in linears])


def scores(head,x):
    # Continue under all three policies to avoid assuming the current decision is the last request.
    std=np.clip((np.asarray(x)-head['center'])/head['scale'],-4,4)
    z=np.column_stack((np.tile(std,(3,1)),np.eye(3)))
    for i,(w,b) in enumerate(head['layers']):
        z=z@np.asarray(w).T+b
        if i<2:z=np.tanh(z)
    return 50*(z-z[:,0,None])


def decide(ck,raw,mask):
    ref=1 if mask[1] else (2 if mask[2] else 0)
    q=np.asarray([ck['mix']@v for v in raw])
    q=q-q[:,ref,None]
    gain=q.mean(0)-ck['uncertainty']*q.std(0)
    gain[ref]+=ck['margin'];gain[~np.asarray(mask)]=-np.inf
    return int(gain.argmax())


def predict(ck,x,mask):
    return decide(ck,[scores(h,x) for h in ck['crew_heads']],mask)


def train(name):
    dest=ROOT/'models'/f'{name}.pt'
    if dest.exists():raise ValueError('This model version is already frozen')
    rows=examples();seeds=sorted({r['seed'] for r in rows})
    groups={s:i%4 for i,s in enumerate(seeds)}
    hold={};heads=[]
    for fold in range(4):
        use=[r for r in rows if groups[r['seed']]!=fold]
        pair=[fit(use,481+fold*19+k) for k in range(2)]
        for i,r in enumerate(rows):
            if groups[r['seed']]==fold and r['source']!='historical':
                hold[i]=[scores(h,r['x']) for h in pair]
        heads+=pair
    candidates=[]
    for mix in ([.55,.35,.10],[.15,.55,.30],[.10,.20,.70]):
        for margin in (0.,4.,10.):
            for uncertainty in (0.,.7):
                settings=dict(mix=mix,margin=margin,uncertainty=uncertainty)
                per=defaultdict(list)
                for i,q in hold.items():
                    r=rows[i];mask=[v is not None for v in r['cost']]
                    a=decide(settings,q,mask);cost=r['cost'][a]-r['cost'][0]
                    per[r['seed']].append(np.clip(cost,-90,90)+6*np.sign(cost))
                candidates.append(dict(**settings,cv=float(np.mean([np.mean(v) for v in per.values()]))))
    best=min(candidates,key=lambda r:r['cv'])
    ck=dict(crew_heads=heads,crew_context=True,geometry=True,features=FEATURES+GEOMETRY+CREW,**best)
    torch.save(ck,dest)
    atomic(dest.with_suffix('.data.json'),rows)
    atomic(dest.with_suffix('.json'),dict(method='Nonlinear paired action-value reinforcement learning, continuation-conditioned; four grouped held-out folds with two initializations',
        states=len(rows),scenes=seeds,sol_oof_snapshots=len(hold),selected=best,candidates=candidates,checkpoint=digest(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');train(ap.parse_args().name)
