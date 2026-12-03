"""Public features and duration-aware on-policy PPO; no historical action labels."""
import hashlib
import numpy as np
import torch
from torch import nn


def features(f):
    p = f['delay_prediction']
    v = [f['t']/600, (600-f['t'])/600, f['progress'][0], f['progress'][1]/10000,
         f['progress'][2] if f['progress'][2] is not None else f['progress'][3],
         f['progress'][3], *f['wind'], f['events'][0]/500, f['events'][1]/10,
         p['mean']/40, p['p50']/40, p['p90']/40, p['p_timeout'], p['p_failure'],
         float(p['available']), p['network_queue']/6, p['announcement_age']/10,
         *[d/150 for d in p['distances']], f['gate_history'][2]/30,
         (f['gate_history'][1] or 0)/600, f['request_cost']/.01]
    for u, candidate in zip(f['U'], f['rl']):
        old = u[4]; target = old[1] or [u[1],u[2]]
        v += [u[1]/100,u[2]/100,u[3]/600,*[float(old[0]==k) for k in range(3)],
              (target[0]-u[1])/100,(target[1]-u[2])/100,float(old[1] is not None),
              u[5]/100,u[6]/600,float(u[7]),u[8]/600,u[9]/81,len(u[10])/10]
        task = candidate['task']; task = {'explore':0,'patrol':0,'fire_sensing':0,
                                         'relay':1,'comm_relay':1,'charge':2,'recharge':2}.get(task,task)
        target = candidate.get('target') or [u[1],u[2]]
        v += [*[float(task==k) for k in range(3)],(target[0]-u[1])/100,(target[1]-u[2])/100]
    tasks = ['auto','move','contain','hold','retreat']
    for r in f['P']:
        target = r[7] or [r[1],r[2]]
        v += [r[1]/100,r[2]/100,float(r[3]),min(r[4]/600,1),
              *[float(r[5]==k) for k in tasks],float(r[6] in ['blocked','waiting_information']),
              float(r[6] in ['completed','holding','expired']),
              (target[0]-r[1])/100,(target[1]-r[2])/100,float(r[7] is not None),
              (r[8] or 0)/600,float(bool(r[9]))]
    for r in f['R']:
        v += [r[1]/400,r[2]/100,r[3]/100,r[4]/81]
    fire = np.zeros((25,2),dtype=np.float32)
    for x,y,size,*_ in f['F']:
        k=min(4,int(x/20))*5+min(4,int(y/20));fire[k,0]+=size/400;fire[k,1]+=1/10
    v += fire.flatten().tolist()
    x=np.asarray(v,dtype=np.float32)
    assert np.isfinite(x).all()
    return np.clip(x,-3,3)


def features_relational(f):
    """Public features plus explicit drone-to-person assignments and geometry.

    These are the positions available in the public frame (possibly stale), not
    future positions or simulator truth. Distances are geometric indicators,
    not predictions that communication will succeed.
    """
    base=features(f)
    people={p[0]:p for p in f['P']}
    extra=[]
    relay_units=[]
    for u,candidate in zip(f['U'],f['rl']):
        old_id=u[4][2]
        task=candidate['task']
        is_relay=task in ('relay','comm_relay')
        new_id=candidate.get('rescuer_id') if is_relay else None
        extra.extend(float(old_id==pid) for pid in range(1,11))
        extra.extend(float(new_id==pid) for pid in range(1,11))
        target=people.get(new_id)
        extra.extend([float(target is not None),
                      float(np.hypot(u[1]-target[1],u[2]-target[2])/150) if target else 0.,
                      min(target[4]/600,1) if target else 0.,
                      float(target[3]) if target else 0.])
        if is_relay: relay_units.append(u)
    for p in f['P']:
        ds=[float(np.hypot(u[1]-p[1],u[2]-p[2])) for u in relay_units]
        extra.extend([min(ds)/150 if ds else 1.,float(any(d<=12 for d in ds)),
                      float(any(c.get('rescuer_id')==p[0] and c['task'] in ('relay','comm_relay') for c in f['rl']))])
    x=np.concatenate((base,np.asarray(extra,dtype=np.float32)))
    assert np.isfinite(x).all()
    return np.clip(x,-3,3)


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.actor=nn.Linear(64,2);self.critic=nn.Linear(64,1)
        nn.init.orthogonal_(self.actor.weight,gain=.01);nn.init.zeros_(self.actor.bias)
    def forward(self,x,mask):
        h=self.encoder(x)
        return self.actor(h).masked_fill(~mask,-1e9), self.critic(h).squeeze(-1)


def parameter_hash(model):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()


def advantages(rows):
    adv=np.zeros(len(rows),np.float32);next_adv=0.
    for i in range(len(rows)-1,-1,-1):
        r=rows[i];next_v=0. if r['terminal'] else rows[i+1]['value']
        delta=r['reward']+next_v-r['value']
        next_adv=delta+(0 if r['terminal'] else .997**r['duration']*next_adv)
        adv[i]=next_adv
    returns=adv+np.asarray([r['value'] for r in rows],np.float32)
    return adv,returns


def update(model,optimizer,rows):
    assert rows and rows[-1]['terminal']
    before=parameter_hash(model)
    x=torch.tensor(np.stack([r['features'] for r in rows]),dtype=torch.float32);m=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    a=torch.tensor([r['action'] for r in rows]);old=torch.tensor([r['log_prob'] for r in rows],dtype=torch.float32)
    adv,ret=advantages(rows);adv=torch.tensor(adv);ret=torch.tensor(ret)
    learn=m.sum(-1)>1;norm=(adv-adv[learn].mean())/(adv[learn].std(unbiased=False)+1e-8) if learn.any() else adv*0
    logs=[]
    for _ in range(4):
        logits,value=model(x,m);dist=torch.distributions.Categorical(logits=logits)
        lp=dist.log_prob(a);ratio=(lp-old).exp()
        pg=-torch.minimum(ratio*norm,ratio.clamp(.8,1.2)*norm)[learn].mean() if learn.any() else logits.sum()*0
        ent=dist.entropy()[learn].mean() if learn.any() else logits.sum()*0
        vl=(value-ret).square().mean();loss=pg+.5*vl-.02*ent
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        logs.append(dict(loss=float(loss.detach()),policy_loss=float(pg.detach()),value_loss=float(vl.detach()),
            entropy=float(ent.detach()),kl=float(((ratio-1)-(lp-old)).mean().detach()),
            clip_fraction=float(((ratio-1).abs()>.2).float().mean().detach()),grad_norm=float(gn)))
    with torch.no_grad():
        logits,value=model(x,m);variance=ret.var(unbiased=False)
        ev=float(1-(ret-value).var(unbiased=False)/variance) if variance>1e-12 else None
    after=parameter_hash(model);assert before!=after
    return dict(before_hash=before,after_hash=after,decisions=len(rows),learnable=int(learn.sum()),
                physical_steps=sum(r['duration'] for r in rows),optimizer_steps=4,epochs=logs,
                explained_variance=ev,mean_request_probability=float(logits.softmax(-1)[:,1].mean()))
