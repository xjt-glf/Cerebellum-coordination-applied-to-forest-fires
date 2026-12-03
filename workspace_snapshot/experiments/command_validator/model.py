"""Public-only temporal/plan encoder and return-based PPO validator."""
import copy
import numpy as np
import torch
from torch import nn
from ..mac_gate.model import features_relational, parameter_hash

PADS=np.asarray([(10,10),(10,90),(90,90),(90,10),(10,50),(50,10),(50,90),(90,50)])
UTASK={'explore':0,'patrol':0,'fire_sensing':0,'relay':1,'comm_relay':1,'charge':2,'recharge':2}
PTASK=['auto','move','contain','hold','retreat']
SECTORS=['any','west','east','south','north']

def encode_plan(plan,current):
    """Only structured action content and delivered public positions; no review text."""
    people={p[0]:p for p in current['P']}; v=[]
    for u,o in zip(current['U'],plan['uavs']):
        task=UTASK.get(o['task'],o['task']);pid=o.get('rescuer_id')
        target=o.get('target'); person=people.get(pid)
        if target is None and task==1 and person is not None:target=person[1:3]
        if target is None and task==2:target=PADS[np.argmin(np.max(np.abs(PADS-np.array(u[1:3])),axis=1))].tolist()
        pos=np.array(u[1:3]);xy=np.array(target if target is not None else pos)
        dist=float(np.max(np.abs(xy-pos)));home=float(np.min(np.max(np.abs(PADS-xy),axis=1)))
        tile=min(4,max(0,int(xy[0]//20)))*5+min(4,max(0,int(xy[1]//20)))
        unknown=next((r[1] for r in current['R'] if r[0]==tile),0)/400
        v += [*[float(task==k) for k in range(3)],float(target is not None),*list(xy/100),
              *list((xy-pos)/100),dist/150,*[float(pid==i) for i in range(1,11)],
              (o.get('ring_radius') or 0)/12,(u[3]-2.5*(dist+home))/600,unknown,float(task!=u[4][0])]
    commands={}
    for c in plan.get('people',[]):
        for pid in c['person_ids']:commands[pid]=c
    for p in current['P']:
        c=commands.get(p[0],{});target=c.get('target');pos=np.array(p[1:3]);xy=np.array(target if target is not None else pos)
        v += [float(bool(c)),*[float(c.get('task')==s) for s in PTASK],float(target is not None),
              *list(xy/100),*list((xy-pos)/100),float(np.linalg.norm(xy-pos))/150,
              c.get('valid_for_ticks',300)/600 if c else 0,
              *[float(c.get('approach_sector','any')==s) for s in SECTORS],
              len(c.get('waypoints',[]))/8,float(p[3]),min(p[4]/600,1)]
    assert len(v)==302,len(v)
    return np.clip(np.asarray(v,np.float32),-3,3)

def encode(request,current,plan,elapsed):
    assert elapsed==current['t']-request['t'] and elapsed>=0
    before=features_relational(request);now=features_relational(current)
    meta=np.asarray([elapsed/40,(600-current['t'])/600,request['delay_prediction']['mean']/40,
        (elapsed-request['delay_prediction']['mean'])/40,
        now[2]-before[2],now[5]-before[5],float(len(plan.get('people',[])))/10,
        float(elapsed>request['delay_prediction']['p90'])],np.float32)
    x=np.concatenate([before,now,now-before,encode_plan(plan,current),meta])
    assert len(x)==1933 and np.isfinite(x).all()
    return np.clip(x,-3,3)

class Validator(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(541,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.plan=nn.Sequential(nn.Linear(302,64),nn.Tanh())
        self.fuse=nn.Sequential(nn.Linear(264,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh())
        self.actor=nn.Linear(64,2);self.value=nn.Linear(64,1);self.branch_q=nn.Linear(64,2)
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        with torch.no_grad():self.actor.bias.copy_(torch.tensor([0.,1.38629436]))
    def forward(self,x):
        h=self.fuse(torch.cat([self.state(x[:,:541]),self.state(x[:,541:1082]),
            self.state(x[:,1082:1623]),self.plan(x[:,1623:1925]),x[:,1925:]],dim=-1))
        return self.actor(h),self.value(h).squeeze(-1),self.branch_q(h)

def update(model,optimizer,episodes,max_epochs=48,kl_stop=.02):
    expected=parameter_hash(model);rows=[];aa=[];rr=[]
    for ep in episodes:
        if not ep.validator_rows:continue
        seq=ep.validator_rows;assert seq[-1]['terminal']
        adv=np.zeros(len(seq),np.float32);carry=0.
        for i in range(len(seq)-1,-1,-1):
            row=seq[i];assert row['policy_hash']==expected
            nv=0 if row['terminal'] else seq[i+1]['value']
            carry=row['reward']+nv-row['value']+(0 if row['terminal'] else .997**row['duration']*carry)
            adv[i]=carry
        rows.extend(seq);aa.extend(adv);rr.extend(adv+np.asarray([r['value'] for r in seq]))
    assert len(rows)>=2,'insufficient real validator decisions'
    x=torch.tensor(np.asarray([r['features'] for r in rows]),dtype=torch.float32)
    actions=torch.tensor([r['action'] for r in rows]);old=torch.tensor([r['log_prob'] for r in rows])
    adv=torch.tensor(np.asarray(aa),dtype=torch.float32);adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    returns=torch.tensor(np.asarray(rr),dtype=torch.float32)
    pair=torch.tensor([r['paired_returns'] for r in rows],dtype=torch.float32)
    centered=pair-pair.mean(-1,keepdim=True)
    # Fixed return scale: 0.1 is ten newly burned cells under this reward.
    pair_adv=(centered/.1).clamp(-3,3)
    with torch.no_grad():
        err=float((torch.distributions.Categorical(logits=model(x)[0]).log_prob(actions)-old).abs().max())
    assert err<1e-5,err
    logs=[]
    # Revision after batch 3: initial 8 epochs barely changed the policy.
    # Keep on-policy batches; allow more optimization under a tighter KL cap.
    for epoch in range(max_epochs):
        logits,value,q=model(x);dist=torch.distributions.Categorical(logits=logits)
        lp=dist.log_prob(actions);ratio=(lp-old).exp()
        pg=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()
        vl=(value-returns).square().mean();ql=nn.functional.smooth_l1_loss(q,pair)
        auxiliary=-(dist.probs*pair_adv).sum(-1).mean()
        entropy=dist.entropy().mean();loss=pg+.5*vl+.2*ql+.5*auxiliary-.02*entropy
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        with torch.no_grad():
            lp2=torch.distributions.Categorical(logits=model(x)[0]).log_prob(actions)
            kl=float(((lp2-old).exp()-1-(lp2-old)).mean())
        logs.append(dict(epoch=epoch+1,loss=float(loss.detach()),policy=float(pg.detach()),value=float(vl.detach()),
            paired_q=float(ql.detach()),paired_policy=float(auxiliary.detach()),entropy=float(entropy.detach()),
            kl=kl,grad_norm=float(gn),clip_fraction=float(((ratio-1).abs()>.15).float().mean().detach())))
        if kl>kl_stop:break
    after=parameter_hash(model);assert after!=expected
    return dict(before_hash=expected,after_hash=after,decisions=len(rows),optimizer_steps=len(logs),max_epochs=max_epochs,kl_stop=kl_stop,
        initial_logprob_error=err,accepts=sum(r['action'] for r in rows),
        paired_reject_better=sum(r['paired_returns'][0]>r['paired_returns'][1]+1e-6 for r in rows),
        paired_accept_better=sum(r['paired_returns'][1]>r['paired_returns'][0]+1e-6 for r in rows),epochs=logs)
