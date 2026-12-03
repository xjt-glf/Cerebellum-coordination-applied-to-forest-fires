"""Paired terminal-return initialization, followed by on-policy clipped PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT,PREVIOUS,SEEDS,read,atomic,digest,GATE_SHA
from .model import Verifier,Policy,save,load
from .engine import run,encode,accept_all

HISTORY=ROOT.parent/'command_validator_revision_20261111/data'
DEV=tuple(range(19241101,19241109))
PPO_SEEDS=tuple(range(18151001,18151025))
PROFILES=(-1,0,1,2,3,4)
assert not set(SEEDS)&(set(DEV)|set(PPO_SEEDS)|set(range(19241001,19241009)))


def historical():
    path=ROOT/'train/history.json'
    if path.exists():return read(path)
    data=[]
    for p in sorted(HISTORY.glob('*.json')):
        for r in read(p):
            assert r['seed'] not in SEEDS and r['seed'] not in DEV
            x=encode(r['request'],r['arrival'],r['plan'])
            reject,accept=r['outcomes']
            data.append(dict(seed=r['seed'],x=x.tolist(),burn_reject=reject['600']['burned'],
                             burn_accept=accept['600']['burned'],kind='historical'))
    atomic(path,data)
    return data


def warm(name, include_current):
    torch.manual_seed(9017)
    rows=historical().copy()
    if include_current:
        for p in sorted((ROOT/'train').glob('fork_*/forks.json')):
            rows.extend(read(p))
    x=torch.tensor(np.asarray([r['x'] for r in rows]),dtype=torch.float32)
    target=torch.tensor([r['burn_reject']-r['burn_accept'] for r in rows],dtype=torch.float32)
    wt=torch.tensor([{'historical':.25,'local':1.,'policy':3.}[r['kind']] for r in rows])
    m=Verifier(x.shape[1])
    m.center.copy_(x.mean(0));m.scale.copy_(x.std(0).clamp_min(.12))
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.04)
    losses=[]
    for i in range(100):
        pred,value=m(x)
        # A two-action fitted advantage measured in terminal fire cells; cap outlier influence.
        loss=(wt*F.smooth_l1_loss(pred,(target/32).clamp(-6,6),reduction='none')).sum()/wt.sum()
        loss=loss+.03*value.square().mean()+.001*sum(w.square().mean() for w in m.actor.parameters())
        opt.zero_grad();loss.backward();opt.step()
        if i%10==0:losses.append(float(loss.detach()))
    sources={k:sum(r['kind']==k for r in rows) for k in ('historical','local','policy')}
    path=ROOT/'models'/f'{name}.pt'
    save(path,m,method='paired terminal-return advantage regression',gate_sha256=GATE_SHA,sources=sources)
    atomic(ROOT/'train'/f'{name}.json',dict(sources=sources,losses=losses,
           train_seeds=sorted({r['seed'] for r in rows}),sha256=digest(path),width=x.shape[1]))
    return m


def rollout(job):
    seed,b,rep,stage,version,stochastic=job
    folder=ROOT/stage/f'{seed}_{b}_{rep}_{version}'
    if (folder/'result.json').exists():return folder
    if version=='accept':
        policy=accept_all
    else:
        policy=Policy(load(ROOT/'models'/f'{version}.pt'),
                      np.random.default_rng(seed+32001+rep*7919) if stochastic else None)
    run(seed,b,rep,policy,f'{stage}_{seed}_{b}_{rep}_{version}',folder)
    return folder


def batch(jobs,n):
    with ProcessPoolExecutor(n) as pool:
        return list(pool.map(rollout,jobs))


def ppo(source,name,seeds,workers):
    jobs=[]
    for i,s in enumerate(seeds):
        b=PROFILES[i%len(PROFILES)]
        jobs.extend([(s,b,0,'train',v,v!='accept') for v in ['accept',source]])
    batch(jobs,workers)
    records=[];scenes=[]
    for s,b,rep,stage,v,_ in jobs:
        if v=='accept':continue
        root=ROOT/'train'/f'{s}_{b}_0_{v}'
        ref=ROOT/'train'/f'{s}_{b}_0_accept'
        base=read(ref/'result.json');sim=read(root/'result.json')
        assert base['initial']==sim['initial']
        rs=read(ref/'steps.json');ss=read(root/'steps.json')
        scenes.append(dict(seed=s,band=b,reference_burn=base['burn'],policy_burn=sim['burn'],rejected=sim['rejected']))
        for row in read(root/'decisions.json'):
            if 'accept' not in row:continue
            t=row['arrival']
            # Peer trajectory is exogenous to the sampled action; reward to go starts at return.
            g=((base['burn']-(rs[t-1]['burned'] if t else base['initial_burn']))-
               (sim['burn']-(ss[t-1]['burned'] if t else sim['initial_burn'])))/50.
            records.append((row,g))
    m=load(ROOT/'models'/f'{source}.pt')
    x=torch.tensor([z['x'] for z,_ in records])
    y=torch.tensor([z['accept'] for z,_ in records],dtype=torch.float32)
    old=torch.tensor([z['probability_accept'] for z,_ in records])
    returns=torch.tensor([v for _,v in records]).clamp(-6,6)
    with torch.no_grad():
        logits,baseline=m(x)
        assert torch.allclose(.05+.90*logits.sigmoid(),old,atol=2e-6)
        advantage=returns-baseline
        advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(.25)
    oldlog=torch.where(y.bool(),old.log(),(1-old).log())
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.02)
    metrics=[]
    for _ in range(10):
        logits,value=m(x);p=.05+.90*logits.sigmoid()
        logprob=torch.where(y.bool(),p.log(),(1-p).log())
        ratio=(logprob-oldlog).exp()
        surrogate=torch.minimum(ratio*advantage,ratio.clamp(.85,1.15)*advantage).mean()
        entropy=-(p*p.log()+(1-p)*(1-p).log()).mean()
        loss=-surrogate+.30*F.smooth_l1_loss(value,returns)-.01*entropy
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        metrics.append(dict(loss=float(loss.detach()),approx_kl=float(((ratio-1)-(logprob-oldlog)).mean().detach()),
                            clipped=float(((ratio-1).abs()>.15).float().mean().detach())))
        if metrics[-1]['approx_kl']>.025:break
    path=ROOT/'models'/f'{name}.pt'
    save(path,m,method='on-policy binary clipped PPO',parent=digest(ROOT/'models'/f'{source}.pt'),gate_sha256=GATE_SHA)
    atomic(ROOT/'train'/f'{name}.json',dict(scenes=scenes,transitions=len(records),metrics=metrics,sha256=digest(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['historical','warm','ppo']);p.add_argument('name')
    p.add_argument('--source');p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=8)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=='ppo':ppo(a.source,a.name,PPO_SEEDS[a.start:a.start+a.count],a.workers)
    else:warm(a.name,a.mode=='warm')
