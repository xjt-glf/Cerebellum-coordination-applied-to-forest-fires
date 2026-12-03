"""On-policy clipped SMDP policy gradients, retaining matched scene-local reference returns."""
import sys
import numpy as np
import torch
from .core import ROOT, FEATURES, write_once
from .fit import train,terminal_data,restore,gains
from .screen import STORE,batch
from ..fire_gate.protocol import read,digest,atomic

PANEL=[(19142001,0),(19142002,4),(19142003,1),(19142004,3),
       (19142005,2),(19142006,4),(19142007,0),(19142008,3)]


def init():
    records=terminal_data()
    subset=[]
    for seed in range(19220413,19220418):
        rows=sorted([r for r in records if r['seed']==seed],key=lambda r:r['t'])
        if len(rows)<4:raise ValueError('First panel still collecting')
        subset+=rows[:4]
    p=ROOT/'models'/'early.pt'
    if not p.exists():train('early',subset)
    p=ROOT/'models'/'sample0.pt'
    if not p.exists():
        param=restore('early')
        param.update(actor=np.zeros((3,len(FEATURES)+1)).tolist(),sample=True,temperature=18.)
        torch.save(param,p)
    return 'sample0'


def update(source,target,specs):
    param=restore(source);zrows=[];anchors=[];masks=[];acts=[];pold=[];adv=[]
    for seed,band in specs:
        d=STORE/'runs'/f'{seed}_{band}_0_{source}'
        metrics=read(d/'result.json');rows=read(d/'decisions.json')
        local=read(STORE/'runs'/f'{seed}_{band}_0_rl'/'result.json')
        assert metrics['initial']==local['initial'] and metrics['policy_hash']==digest(ROOT/'models'/f'{source}.pt')
        for r in rows:
            g=gains(param,r['x']);g[1:]-=param['margin']
            zrows.append(np.r_[1.,(np.array(r['x'])-param['center'])/param['scale']])
            anchors.append(np.clip(g/param['temperature'],-8,8));masks.append(r['mask'])
            acts.append(r['action']);pold.append(r['probabilities'])
            # gamma=1: the return advantage is the terminal difference; same prefix cancels.
            adv.append((local['burn']-metrics['burn'])/100)
    z=torch.tensor(np.array(zrows),dtype=torch.float32);offset=torch.tensor(np.array(anchors),dtype=torch.float32)
    legal=torch.tensor(masks);a=torch.tensor(acts);old=torch.tensor(pold);A=torch.tensor(adv,dtype=torch.float32)
    A=A/A.square().mean().sqrt().clamp_min(.1)
    w=torch.nn.Parameter(torch.tensor(param['actor'],dtype=torch.float32));optimizer=torch.optim.Adam([w],lr=.015)
    def distribution():return torch.distributions.Categorical(logits=(z@w.T+offset).masked_fill(~legal,-1e9))
    assert torch.allclose(distribution().probs,old,atol=2e-5)
    history=[]
    for epoch in range(20):
        d=distribution();ratio=(d.log_prob(a)-old.gather(1,a[:,None]).squeeze(1).log()).exp()
        loss=-(torch.minimum(ratio*A,ratio.clamp(.8,1.2)*A)).mean()-.005*d.entropy().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([w],1.);optimizer.step()
        with torch.no_grad():
            p=distribution().probs
            kl=(old*(old.clamp_min(1e-9).log()-p.clamp_min(1e-9).log())).sum(1).mean().item()
            history.append([float(loss.detach()),kl])
        if kl>.035:break
    dest=ROOT/'models'/f'{target}.pt'
    if dest.exists():raise ValueError('Frozen candidate exists')
    out=dict(param,actor=w.detach().tolist(),sample=False)
    torch.save(out,dest)
    atomic(dest.with_suffix('.json'),dict(source=source,episodes=specs,decisions=len(acts),
           objective='terminal burned cells relative to paired local baseline; gamma=1, no per-request cost',
           action_counts=np.bincount(acts,minlength=3).tolist(),loss_kl=history,checkpoint=digest(dest)))


if __name__=='__main__':
    if sys.argv[1]=='init':init()
    elif sys.argv[1]=='collect':
        source=sys.argv[2];idx=int(sys.argv[3])
        specs=PANEL[4*idx:4*idx+4]
        batch([(s,b,0,a) for s,b in specs for a in ('rl',source)],4)
    elif sys.argv[1]=='update':update(sys.argv[2],sys.argv[3],PANEL[:4])
