"""Improve a frozen PPO using matched terminal action returns with a low-delay trust region."""
import argparse
import copy
import numpy as np
import torch
from .core import ROOT,OLD_PANELS
from .fit import restore,choose,gains
from .fleet import features
from .factored import load_rows
from .screen import batch
from ..fire_gate.protocol import read,atomic,digest


def collect_rows():
    source=restore('fleet_sample')
    source.update(sample=False,exploration=0.)
    rows=[];cache={}
    for r in load_rows():
        h=r['hash']
        if h not in cache:
            roots=[ROOT/'sol',ROOT/'live',*[d/'test' for d in OLD_PANELS]]
            path=next(d/'answers'/h for d in roots if (d/'answers'/h).exists())
            cache[h]=features(read(path)['observation'])
        x=r['x'][:25]+cache[h];mask=[v is not None for v in r['cost']]
        rows.append(dict(seed=r['seed'],band=r['band'],x=x,mask=mask,source=r['source'],
                         cost=r['cost'],cov=r['cov'],hash=h,continuation=r['continuation']))
    return source,rows


def fit(source,rows,epochs,strength):
    x=np.array([r['x'] for r in rows]);z=(x-source['center'])/source['scale']
    z=torch.tensor(np.column_stack((np.ones(len(x)),z)),dtype=torch.float32)
    offsets=[];returns=[]
    for r in rows:
        g=gains(source,r['x']);g[1:]-=source['margin'];offsets.append(np.clip(g/source['temperature'],-8,8))
        returns.append([0. if c is None else (r['cost'][0]-c+12*(v-r['cov'][0]))/65
                        for c,v in zip(r['cost'],r['cov'])])
    cost=torch.tensor(returns,dtype=torch.float32).clamp(-3,3)
    mask=torch.tensor([r['mask'] for r in rows])
    offset=torch.tensor(np.array(offsets),dtype=torch.float32)
    w=torch.nn.Parameter(torch.tensor(source['actor'],dtype=torch.float32))
    def prob():return (z@w.T+offset).masked_fill(~mask,-1e9).softmax(-1)
    old=prob().detach();adv=cost-(old*cost).sum(1,keepdim=True)
    importance=torch.tensor([{'historical':.45,'sol-local':1.2,'sol-policy':1.7}[r['source']] for r in rows])
    # Penalize distribution drift most in fast-link states; permit larger corrections on slow links.
    regularizer=torch.tensor([strength*(1+3*max(0.,1.-r['x'][1]/.65)) for r in rows])
    opt=torch.optim.Adam([w],lr=.006)
    for _ in range(epochs):
        curr=prob();ratio=curr/old.clamp_min(1e-8)
        surrogate=(old*torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)).sum(1)
        kl=(old*(old.clamp_min(1e-8).log()-curr.clamp_min(1e-8).log())).sum(1)
        loss=(importance*(-surrogate+regularizer*kl)).sum()/importance.sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([w],.8);opt.step()
    return dict(source,actor=w.detach().tolist())


def train(name):
    dest=ROOT/'models'/f'{name}.pt'
    if dest.exists():return
    torch.set_num_threads(1);base,rows=collect_rows()
    seeds=sorted({r['seed'] for r in rows})
    groups={s:i%4 for i,s in enumerate(seeds)}
    trials=[]
    for epochs in [5,18,40]:
        for strength in [.2,1.,3.]:
            fold_models={i:fit(base,[r for r in rows if groups[r['seed']]!=i],epochs,strength) for i in range(4)}
            gaps={};slow={}
            for r in rows:
                if r['source']=='historical':continue
                m=fold_models[groups[r['seed']]]
                a=choose(m,r['x'],r['mask'])[0];prior=choose(base,r['x'],r['mask'])[0]
                diff=r['cost'][a]-r['cost'][prior]
                gaps.setdefault(r['seed'],[]).append(diff)
                if r['x'][1]>.6:slow.setdefault(r['seed'],[]).append(diff)
            avg=lambda v:float(np.mean([np.mean(vv) for vv in v.values()]))
            trials.append(dict(epochs=epochs,strength=strength,mean_cells=avg(gaps),slow_cells=avg(slow)))
    best=min(trials,key=lambda t:t['mean_cells']+.6*t['slow_cells'])
    ck=fit(base,rows,best['epochs'],best['strength']);torch.save(ck,dest)
    atomic(dest.with_suffix('.data.json'),rows)
    atomic(dest.with_suffix('.json'),dict(method='Counterfactual clipped action-value improvement around ranked1 using terminal simulation returns; causal fleet features and lower-latency KL constraint',
        training_states=len(rows),training_seeds=seeds,selected=best,candidates=trials,checkpoint=digest(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');args=ap.parse_args();train(args.name)
    batch([(s,b,0,args.name) for b in [4,0,-1,1,2,3] for s in range(19241001,19241009)],3)
