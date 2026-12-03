"""Learned gate and verifier with acceptance age, progress and waypoint geometry."""
import numpy as np
import torch
from torch import nn

from ..mac_gate.model import Gate as OldGate,features_relational,parameter_hash,advantages
from ..command_validator.model import Validator as OldValidator,encode as old_encode
from .execution import canonical_route

EXTRA_DIM=480
GATE_DIM=541+EXTRA_DIM
VALIDATOR_EXTRA=EXTRA_DIM*3+320
VALIDATOR_DIM=1933+VALIDATOR_EXTRA
EVENTS=['completed','expired','coverage_fallback','progress_stalled','activated','delivery_expired']


def route_features(points,position):
    values=[];previous=np.asarray(position,dtype=float)
    for i in range(8):
        if i<len(points):
            p=np.asarray(points[i],dtype=float)
            values.extend([1.,*(p-np.asarray(position))/100,float(np.linalg.norm(p-previous))/150]);previous=p
        else:values.extend([0.]*4)
    return values


def extra_features(frame):
    f=frame['acceptance_feedback']
    v=[min((f[k] if f[k] is not None else 600)/600,1) for k in ['adopted_age','rejected_age','returned_age']]
    v += [f['adopted']/30,f['rejected']/30,f['failed']/30,float(f['adopted_age'] is not None),f['last_result']/2]
    missions={m['id']:m for m in frame['missions']}
    for p in frame['P']:
        m=missions[p[0]]
        v += [m['order_age']/600,m['remaining']/300,m['progress']/20,m['movement']/20,
            float(m['stalled']),m['window']/20,m['outcome_age']/600]
        v += [float(m['outcome']==kind) for kind in EVENTS]
        v += route_features(m['waypoints'],p[1:3])
        distances=[np.linalg.norm(np.asarray(p[1:3])-np.asarray(c[:2])) for c in frame['F']]
        v += [min(distances)/150 if distances else 1.]
    for age,protected,adopted_age in frame['execution_contracts']:
        v += [age/100,float(protected),min(adopted_age/600,1)]
    x=np.asarray(v,dtype=np.float32);assert len(x)==EXTRA_DIM and np.isfinite(x).all(),len(x)
    return np.clip(x,-3,3)


def gate_features(frame):
    return np.concatenate([features_relational(frame),extra_features(frame)])


def proposed_routes(plan,current):
    commands={pid:c for c in plan.get('people',[]) for pid in c['person_ids']}
    values=[]
    for p in current['P']:
        c=commands.get(p[0],{});points=canonical_route(c)
        values+=route_features(points,p[1:3])
    assert len(values)==320
    return np.clip(np.asarray(values,np.float32),-3,3)


def validator_features(request,current,plan,elapsed):
    before,now=extra_features(request),extra_features(current)
    x=np.concatenate([old_encode(request,current,plan,elapsed),before,now,now-before,proposed_routes(plan,current)])
    assert len(x)==VALIDATOR_DIM
    return x


class Gate(nn.Module):
    def __init__(self,old=None):
        super().__init__()
        self.base=OldGate(541)
        if old is not None:self.base.load_state_dict(old)
        self.extra=nn.Sequential(nn.Linear(EXTRA_DIM,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.actor=nn.Linear(128,2);self.critic=nn.Linear(128,1)
        with torch.no_grad():
            self.actor.weight.zero_();self.actor.weight[:,:64].copy_(self.base.actor.weight*.2)
            self.actor.bias.copy_(torch.tensor([0.,-.4]));self.critic.weight.zero_();self.critic.bias.zero_()
        # These unused old heads do not take part in either training objective.
        for layer in [self.base.actor,self.base.critic]:
            for p in layer.parameters():p.requires_grad_(False)
    def forward(self,x,mask=None):
        h=torch.cat([self.base.encoder(x[:,:541]),self.extra(x[:,541:])],dim=-1)
        logits=self.actor(h)
        if mask is not None:logits=logits.masked_fill(~mask,-1e9)
        return logits,self.critic(h).squeeze(-1)


class Validator(nn.Module):
    def __init__(self,old=None):
        super().__init__();self.base=OldValidator()
        if old is not None:self.base.load_state_dict(old)
        self.extra=nn.Sequential(nn.Linear(VALIDATOR_EXTRA,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.actor=nn.Linear(128,2);self.critic=nn.Linear(128,1)
        with torch.no_grad():
            self.actor.weight.zero_();self.actor.weight[:,:64].copy_(self.base.actor.weight*.5)
            self.actor.bias.copy_(self.base.actor.bias*.5+torch.tensor([0.,.7]))
            self.critic.weight.zero_();self.critic.bias.zero_()
        for layer in [self.base.actor,self.base.value,self.base.branch_q]:
            for p in layer.parameters():p.requires_grad_(False)
    def forward(self,x,mask=None):
        b=x[:,:1933]
        h=self.base.fuse(torch.cat([self.base.state(b[:,:541]),self.base.state(b[:,541:1082]),
            self.base.state(b[:,1082:1623]),self.base.plan(b[:,1623:1925]),b[:,1925:]],dim=-1))
        h=torch.cat([h,self.extra(x[:,1933:])],dim=-1)
        return self.actor(h),self.critic(h).squeeze(-1)


def ppo_update(model,optimizer,sequences,epochs=12,clip=.15,kl_stop=.025):
    """Actual on-policy complete trajectories only; no imitation or RL-only branch labels."""
    sequences=[s for s in sequences if s]
    assert sequences and all(s[-1]['terminal'] for s in sequences)
    expected=parameter_hash(model);rows=[];aa=[];rr=[]
    actor_before=torch.cat([p.detach().flatten().clone() for p in model.actor.parameters()])
    extra_before=torch.cat([p.detach().flatten().clone() for p in model.extra.parameters()])
    for sequence in sequences:
        assert all(r['policy_hash']==expected for r in sequence)
        a,ret=advantages(sequence);aa.extend(a);rr.extend(ret);rows.extend(sequence)
    x=torch.tensor(np.asarray([r['features'] for r in rows]),dtype=torch.float32)
    masks=torch.tensor([r.get('mask',[True,True]) for r in rows],dtype=torch.bool)
    actions=torch.tensor([r['action'] for r in rows]);oldlp=torch.tensor([r['log_prob'] for r in rows])
    adv=torch.tensor(np.asarray(aa),dtype=torch.float32);returns=torch.tensor(np.asarray(rr),dtype=torch.float32)
    learn=masks.sum(-1)>1;norm=(adv-adv[learn].mean())/(adv[learn].std(unbiased=False)+1e-8)
    with torch.no_grad():
        err=float((torch.distributions.Categorical(logits=model(x,masks)[0]).log_prob(actions)-oldlp).abs().max())
    assert err<1e-5,err
    logs=[]
    for epoch in range(epochs):
        logits,value=model(x,masks);dist=torch.distributions.Categorical(logits=logits)
        lp=dist.log_prob(actions);ratio=(lp-oldlp).exp()
        pg=-torch.minimum(ratio*norm,ratio.clamp(1-clip,1+clip)*norm)[learn].mean()
        vl=(value-returns).square().mean();entropy=dist.entropy()[learn].mean()
        loss=pg+.5*vl-.015*entropy
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        with torch.no_grad():
            newlp=torch.distributions.Categorical(logits=model(x,masks)[0]).log_prob(actions)
            kl=float(((newlp-oldlp).exp()-1-(newlp-oldlp)).mean())
        logs.append(dict(epoch=epoch+1,policy_loss=float(pg.detach()),value_loss=float(vl.detach()),
            entropy=float(entropy.detach()),kl=kl,grad_norm=float(gn)))
        if kl>kl_stop:break
    with torch.no_grad():
        logits,value=model(x,masks);var=returns.var(unbiased=False)
        ev=float(1-(returns-value).var(unbiased=False)/var) if var>1e-12 else None
    after=parameter_hash(model);assert expected!=after
    actor_after=torch.cat([p.detach().flatten() for p in model.actor.parameters()])
    extra_after=torch.cat([p.detach().flatten() for p in model.extra.parameters()])
    return dict(before_hash=expected,after_hash=after,trajectories=len(sequences),decisions=len(rows),
        actual_policy_logprob_error=err,optimizer_steps=len(logs),epochs=logs,
        actor_parameter_l2_change=float(torch.linalg.vector_norm(actor_after-actor_before)),
        extra_encoder_l2_change=float(torch.linalg.vector_norm(extra_after-extra_before)),
        explained_variance=ev,mean_action1_probability=float(logits.softmax(-1)[:,1].mean()))
