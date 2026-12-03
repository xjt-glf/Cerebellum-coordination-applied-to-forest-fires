"""On-policy PPO with bounded terminal utilities for the actual seed-level comparisons."""
import argparse
import json
import numpy as np
import torch
from .core import ROOT
from .screen import STORE, batch
from .online import PANEL
from .fit import restore, gains
from .geometry import features as geometry_features
from ..fire_gate.protocol import read, atomic, digest


def stochastic(source,name,temperature=15.,epsilon=0.):
    dest=ROOT/'models'/f'{name}.pt'
    if dest.exists():return
    p=restore(source)
    if 'actor' not in p:
        p.update(actor=np.zeros((3,len(p['center'])+1)).tolist(),temperature=temperature)
    p['sample']=True
    p['exploration']=epsilon
    torch.save(p,dest)
    atomic(dest.with_suffix('.json'),dict(parent=source,parent_sha256=digest(ROOT/'models'/f'{source}.pt'),
        checkpoint=digest(dest),mode='training categorical sampling'))


def utility(burn,reference,best):
    # Each bonus is in cell-equivalent units. Bonuses saturate on extreme wins or losses.
    return -burn+18*np.tanh((reference-burn)/20)+18*np.tanh((best-burn)/20)


def update(source,name,specs,time_credit=False):
    ck=restore(source)
    z=[];anchors=[];masks=[];actions=[];old=[];returns=[];scene_metrics=[]
    for seed,band,rep in specs:
        paths={a:STORE/'runs'/f'{seed}_{band}_{rep}_{a}' for a in [source,'rl','h3','always']}
        metrics={a:read(d/'result.json') for a,d in paths.items()}
        assert len({m['initial'] for m in metrics.values()})==1
        assert metrics[source]['policy_hash']==digest(ROOT/'models'/f'{source}.pt')
        ref=metrics['always']['burn'];best=min(metrics[k]['burn'] for k in ['always','rl','h3'])
        # Baseline is action-independent at a fixed scene/stream. Shape only terminal utility.
        u=utility(metrics[source]['burn'],ref,best)-utility(metrics['rl']['burn'],ref,best)
        penalty=20*max(0.,metrics['always']['coverage']-.05-metrics[source]['coverage'])
        assessment=(u-penalty)/100.
        scene_metrics.append(dict(seed=seed,band=band,repeat=rep,burn=metrics[source]['burn'],
                                  always=ref,best=best,local=metrics['rl']['burn'],advantage=assessment))
        if time_credit:
            candidate_steps=read(paths[source]/'steps.json')
            local_steps=read(paths['rl']/'steps.json')
        for r in read(paths[source]/'decisions.json'):
            x=r['x'];g=gains(ck,x);g[1:]-=ck['margin']
            z.append(np.r_[1.,(np.array(x)-ck['center'])/ck['scale']])
            anchors.append(np.clip(g/ck['temperature'],-8,8));masks.append(r['mask'])
            score=assessment
            if time_credit:
                t=r['t']
                current=candidate_steps[t-1]['burned'] if t else metrics[source]['initial_burn']
                local_now=local_steps[t-1]['burned'] if t else metrics['rl']['initial_burn']
                # The physical prefix is sunk. The reference remaining growth is independent
                # of the action sampled at this decision. Neither truth nor baseline enters x.
                projected=current+metrics['rl']['burn']-local_now
                raw=utility(metrics[source]['burn'],ref,best)-utility(projected,ref,best)
                # Protect coverage in the remaining horizon, after charging the same sunk prefix.
                cov_diff=sum(l['coverage']-c['coverage'] for l,c in zip(local_steps[t:],candidate_steps[t:]))/600
                score=(raw-80*max(0.,cov_diff-.05*(600-t)/600))/100
            actions.append(r['action']);old.append(r['probabilities']);returns.append(score)
    z=torch.tensor(np.array(z),dtype=torch.float32);offset=torch.tensor(np.array(anchors),dtype=torch.float32)
    legal=torch.tensor(masks);a=torch.tensor(actions);old=torch.tensor(old)
    adv=torch.tensor(returns,dtype=torch.float32);adv=adv/adv.square().mean().sqrt().clamp_min(.2)
    w=torch.nn.Parameter(torch.tensor(ck['actor'],dtype=torch.float32))
    optimizer=torch.optim.Adam([w],lr=.008)
    def dist():
        probs=(z@w.T+offset).masked_fill(~legal,-1e9).softmax(-1)
        epsilon=ck.get('exploration',0.)
        return torch.distributions.Categorical(probs=(1-epsilon)*probs+epsilon*legal/legal.sum(1,keepdim=True))
    assert torch.allclose(dist().probs,old,atol=3e-5)
    lp=old.gather(1,a[:,None]).squeeze(1).log();history=[]
    for epoch in range(16):
        d=dist();ratio=(d.log_prob(a)-lp).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()-.002*d.entropy().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([w],.8);optimizer.step()
        with torch.no_grad():
            kl=float((old*(old.clamp_min(1e-9).log()-dist().probs.clamp_min(1e-9).log())).sum(1).mean())
        history.append([float(loss.detach()),kl])
        if kl>.025:break
    dest=ROOT/'models'/f'{name}.pt';assert not dest.exists()
    torch.save(dict(ck,actor=w.detach().tolist(),sample=False,exploration=0.),dest)
    atomic(dest.with_suffix('.json'),dict(source=source,scenes=scene_metrics,decisions=len(a),
        loss_kl=history,checkpoint=digest(dest),time_specific_credit=time_credit,
        advantage_min=float(adv.min()),advantage_max=float(adv.max()),
        objective='terminal negative fire plus two bounded win utilities; coverage guard above 5pp loss'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['stochastic','collect','update'])
    ap.add_argument('source');ap.add_argument('name',nargs='?');ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int,default=4);ap.add_argument('--repeat',type=int,default=0)
    ap.add_argument('--arms',nargs='+');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--natural',action='store_true');ap.add_argument('--time-credit',action='store_true')
    ap.add_argument('--epsilon',type=float,default=0.)
    o=ap.parse_args()
    panel=[(19146001+i,-1) for i in range(64)] if o.natural else PANEL
    specs=[(s,b,o.repeat) for s,b in panel[o.start:o.start+o.count]]
    if o.mode=='stochastic':stochastic(o.source,o.name,epsilon=o.epsilon)
    elif o.mode=='update':update(o.source,o.name,specs,o.time_credit)
    else:batch([(*spec,a) for spec in specs for a in (o.arms or [o.source,'rl','h3','always'])],o.workers)
