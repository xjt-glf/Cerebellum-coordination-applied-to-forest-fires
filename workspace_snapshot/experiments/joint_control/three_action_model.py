"""Three-action PPO with complete paired-reference return control variates.

The reference rollout starts from the same initial scene, NOT the same current
state at every decision. Its time-indexed return is an action-independent
baseline, not an exact counterfactual Q(s,a) or a supervised action label.
"""
import copy
import math
import numpy as np
import torch
from torch import nn

from . import models, revision
from ..mac_gate.model import parameter_hash

ACTIONS = ['L', 'QH', 'QR']
RISK_DIM = 36
DIM = models.GATE_DIM + RISK_DIM


def candidate_summary(frame, orders):
    people = {p[0]:p for p in frame['P']}
    duration = min(40., frame['delay_prediction']['mean'])
    task_ids={'explore':0,'patrol':0,'fire_sensing':0,'relay':1,'comm_relay':1,'charge':2,'recharge':2}
    counts=[0,0,0];switches=0;travel=0.;positions=[]
    for u,order in zip(frame['U'],orders):
        task=task_ids[order['task']];counts[task]+=1;switches+=task!=u[4][0]
        target=order.get('target')
        if target is None and order.get('rescuer_id') in people:
            target=people[order['rescuer_id']][1:3]
        xy=np.asarray(u[1:3],float)
        if target is not None:
            delta=np.asarray(target,float)-xy;dist=float(np.max(np.abs(delta)))
            travel+=dist/100;xy=xy+delta*min(1.,duration/max(dist,1e-9))
        positions.append((xy,u[3]-2.5*duration))
    # Optimistic geometry indicators based ONLY on delivered (possibly stale)
    # coordinates and straight-line UAV travel; not a simulator forecast.
    margins=[];critical=[];fresh=[]
    for p in frame['P']:
        ds=[float(np.linalg.norm(xy-np.asarray(p[1:3]))) for xy,energy in positions if energy>0]
        linked=bool(ds and min(ds)<=12);margins.append(float(linked))
        if p[4]<=1:fresh.append(float(linked))
        if p[5] in ['move','contain','retreat','hold']:critical.append(float(linked))
    return [*[n/4 for n in counts],switches/4,travel/4,
            np.mean(margins),np.mean(fresh) if fresh else 0,
            np.mean(critical) if critical else 0,
            sum(energy<=0 for _,energy in positions)/4,
            sum(p[4]>20 for p in frame['P'])/10]


def features(frame):
    qh=frame['wait_candidates']['QH'];qr=frame['wait_candidates']['QR']
    a=candidate_summary(frame,qh);b=candidate_summary(frame,qr)
    people=frame['P'];missions=frame['missions'];f=frame['acceptance_feedback']
    extra=a+b+[x-y for x,y in zip(a[:3],b[:3])]
    extra += [float(frame['gate_history'][0]==x) for x in ACTIONS]
    extra += [float(f['adopted']>0),sum(p[5]!='auto' for p in people)/10,
              sum(m['stalled'] for m in missions)/10,
              sum(m['outcome']=='coverage_fallback' and m['outcome_age']<=40 for m in missions)/10,
              sum(c[2] for c in frame['F'])/500,
              sum(all(q is None for q in c[3:]) for c in frame['F'])/10,
              sum(u[3]<250 for u in frame['U'])/4,
              max(0.,float(frame['progress'][2] or frame['progress'][3])-frame['progress'][3]),
              min(frame['delay_prediction']['mean']/40,2),min(frame['delay_prediction']['p90']/40,2)]
    assert len(extra)==RISK_DIM,len(extra)
    x=np.concatenate([models.gate_features(frame),np.asarray(extra,np.float32)])
    assert len(x)==DIM and np.isfinite(x).all()
    return np.clip(x,-3,3)


class Policy(nn.Module):
    def __init__(self, source=None):
        super().__init__();base=models.Gate()
        if source is not None:base.load_state_dict(source)
        self.encoder=base.base.encoder;self.missions=base.extra
        for layer in [self.encoder,self.missions]:
            for p in layer.parameters():p.requires_grad_(False)
        self.risk=nn.Sequential(nn.Linear(RISK_DIM,32),nn.Tanh())
        self.actor=nn.Linear(160,3)
        with torch.no_grad():
            self.actor.weight.zero_();self.actor.bias.copy_(torch.log(torch.tensor([.2,.65,.15])))
    def forward(self,x,mask):
        h=torch.cat([self.encoder(x[:,:541]),self.missions(x[:,541:1021]),self.risk(x[:,1021:])],-1)
        logits=self.actor(h)
        # QH has no distinct semantics before a first accepted plan. Fold its
        # probability into QR, instead of accidentally biasing cold start to L.
        cold=~mask[:,1] & mask[:,2]
        folded=torch.logsumexp(logits[:,1:],dim=-1)
        logits=torch.stack([logits[:,0],logits[:,1],torch.where(cold,folded,logits[:,2])],-1)
        return logits.masked_fill(~mask,-1e9)


class Gate(nn.Module):
    def __init__(self, source=None):
        super().__init__();self.policy=Policy(source);self.value=revision.Value(DIM)
    def forward(self,x,mask):return self.policy(x,mask),self.value(x)


def returns_at_steps(episode):
    reward=np.asarray([s['reward'] for s in episode.reward_steps],np.float64)
    for r in episode.rows:
        if r['request_cost']:reward[r['t']]-=r['request_cost']
    return np.r_[np.cumsum(reward[::-1])[::-1],0.]


def update(gate,optimizer,pairs,version):
    before=parameter_hash(gate.policy);rows=[];raw=[];targets=[];episode_diagnostics=[]
    for policy,reference in pairs:
        assert policy.seed==reference.seed and policy.env.w.t==reference.env.w.t==600
        assert policy.rows[-1]['terminal'] and all(r['policy_hash']==before for r in policy.rows)
        ret=returns_at_steps(policy);ref=returns_at_steps(reference)
        assert abs(ret[0]-sum(r['reward'] for r in policy.rows))<1e-6
        for row in policy.rows:
            rows.append(row);raw.append(ret[row['t']]-ref[row['t']]);targets.append(ret[row['t']])
        episode_diagnostics.append(dict(seed=policy.seed,policy_return=float(ret[0]),
            reference_return=float(ref[0]),return_difference=float(ret[0]-ref[0]),
            policy_actions=np.bincount([r['action'] for r in policy.rows],minlength=3).tolist()))
    # JSON/list round trips erase numpy float32; restore the rollout dtype.
    x=torch.tensor(np.asarray([r['features'] for r in rows]),dtype=torch.float32)
    mask=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    a=torch.tensor([r['action'] for r in rows],dtype=torch.long)
    old=torch.tensor([r['log_prob'] for r in rows]);adv=torch.tensor(raw,dtype=torch.float32)
    # No action-duration division and no global early/late mean subtraction.
    norm=(adv/adv.std(unbiased=False).clamp_min(.05)).clamp(-5,5)
    with torch.no_grad():
        error=float((torch.distributions.Categorical(logits=gate.policy(x,mask)).log_prob(a)-old).abs().max())
        old_probs=gate.policy(x,mask).softmax(-1)
    assert error<1e-5,error
    actor_before=torch.cat([p.detach().flatten().clone() for p in gate.policy.actor.parameters()])
    logs=[]
    for epoch in range(12):
        logits=gate.policy(x,mask);dist=torch.distributions.Categorical(logits=logits)
        ratio=(dist.log_prob(a)-old).exp();learn=mask.sum(-1)>1
        pg=-torch.minimum(ratio*norm,ratio.clamp(.85,1.15)*norm)[learn].mean()
        entropy=dist.entropy()[learn].mean();loss=pg-.01*entropy
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(gate.policy.parameters(),.5);optimizer.step()
        with torch.no_grad():
            nd=torch.distributions.Categorical(logits=gate.policy(x,mask));newlp=nd.log_prob(a)
            kl=float((old_probs*(old_probs.clamp_min(1e-20).log()-nd.probs.clamp_min(1e-20).log())).sum(-1).mean())
        logs.append(dict(epoch=epoch+1,policy_loss=float(pg.detach()),entropy=float(entropy.detach()),kl=kl))
        if kl>.015:break
    after=parameter_hash(gate.policy);assert after!=before
    # Critic fitted independently; it cannot change policy features or weights.
    target=torch.tensor(targets,dtype=torch.float32);opt=torch.optim.AdamW(gate.value.parameters(),lr=.001)
    for _ in range(120):
        loss=(gate.value(x)-target).square().mean();opt.zero_grad();loss.backward();opt.step()
    assert parameter_hash(gate.policy)==after
    by_action=[dict(action=ACTIONS[i],n=int((a==i).sum()),mean_reference_centered_return=float(adv[a==i].mean()) if (a==i).any() else None) for i in range(3)]
    return dict(update=version+1,algorithm='on-policy clipped PPO with paired-seed time-indexed reference return baseline',
        before_hash=before,after_hash=after,trajectories=len(pairs),decisions=len(rows),
        optimizer_steps=len(logs),logprob_error=error,epochs=logs,
        actor_parameter_l2_change=float(torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in gate.policy.actor.parameters()])-actor_before)),
        action_counts=np.bincount([r['action'] for r in rows],minlength=3).tolist(),
        mean_action_probabilities=gate.policy(x,mask).softmax(-1).detach().mean(0).tolist(),
        raw_advantages_by_action=by_action,paired_episodes=episode_diagnostics,
        critic_loss=float(loss.detach()),critic_preserved_actor=True,
        limitation='Reference return is from matched initial scene/time, not an exact same-state counterfactual advantage')
