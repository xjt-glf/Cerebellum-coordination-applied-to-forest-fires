"""Public comparative action values, preserving actual command semantics.

Geometric coverage projections are input proxies, not simulator lookahead.
The actor is greedy/conservative improvement over fitted Monte Carlo Q values.
"""
import copy
import numpy as np
import torch
from torch import nn
from .model import PADS,PTASK,SECTORS
from ..mac_gate import runtime  # prepare the hashed historical runtime first
from lowlevel.task_spec import UavOrder

def summary(f):
    p=f['delay_prediction'];u=f['U'];people=f['P'];out=[]
    progress=f['progress'];out += [f['t']/600,*[0 if x is None else x for x in progress[:1]],
        progress[1]/10000,progress[2] if progress[2] is not None else progress[3],progress[3],
        *f['wind'],f['events'][0]/500,f['events'][1]/10,
        p['mean']/40,p['p90']/40,p['p_failure'],p['p_timeout'],float(p['available']),
        (f['gate_history'][1] or 0)/600,f['gate_history'][2]/30]
    out += [float(np.mean([x[3]/600 for x in u])),float(np.min([x[3]/600 for x in u])),
        float(np.mean([min(x[4]/600,1) for x in people])),
        sum(x[6] in ['completed','expired','holding'] for x in people)/10,
        sum(x[5] in ['contain','move'] for x in people)/10]
    fire=np.zeros((25,2),np.float32)
    for x,y,n,*_ in f['F']:
        k=min(4,max(0,int(x//20)))*5+min(4,max(0,int(y//20)))
        fire[k,0]+=n/400;fire[k,1]+=.1
    return np.asarray(out+fire.flatten().tolist(),np.float32)

def candidate(frame,plan):
    people=frame['P'];pos=np.array([p[1:3] for p in people],float)
    fires=np.array([c[:2] for c in frame['F']],float).reshape(-1,2)
    orders=[UavOrder.from_llm_json(o) for o in plan['uavs']]
    targets=[];endpoints=[];rows=[]
    for u,o in zip(frame['U'],orders):
        start=np.array(u[1:3],float);target=o.target
        person=next((p for p in people if p[0]==o.rescuer_id),None)
        if target is None and o.task==1 and person is not None:target=person[1:3]
        if target is None and o.task==2:target=PADS[np.argmin(np.max(np.abs(PADS-start),axis=1))]
        xy=np.array(start if target is None else target,float)
        delta=xy-start;distance=float(np.max(np.abs(delta)))
        endpoint=start+np.clip(delta,-20,20) if u[3]>50 else start
        home=float(np.min(np.max(np.abs(PADS-xy),axis=1)))
        k=min(4,max(0,int(xy[0]//20)))*5+min(4,max(0,int(xy[1]//20)))
        tile=next((r for r in frame['R'] if r[0]==k),None)
        nearest_fire=float(np.linalg.norm(fires-xy,axis=1).min()) if len(fires) else 150.
        # Intentional project convention: explore/patrol share task 0. The user
        # asked to preserve this compromise given the frozen actor's patrol limit.
        row=[*[float(o.task==j) for j in range(3)],
            float(o.target is not None),float(o.rescuer_id is not None),
            *list(start/100),*list(xy/100),*list(delta/100),distance/100,
            u[3]/600,(u[3]-2.5*(distance+home))/600,float(u[7]),
            float(o.task==2 and u[3]>=570),nearest_fire/150,
            (tile[1]/400 if tile else 0),float(o.task!=u[4][0]),
            (o.ring_radius or 0)/12,float(o.ring_radius is not None),float(o.proactive_handover),
            (person[4]/600 if person else 0),float(person[3]) if person else 0,
            *list(endpoint/100),*[float(np.linalg.norm(xy-p)<=12) for p in pos],
            *[float(o.rescuer_id==p[0]) for p in people]]
        rows.append(row);targets.append(xy);endpoints.append(endpoint)
    endpoints=np.asarray(endpoints);starts=np.asarray([u[1:3] for u in frame['U']]);alive=np.array([u[3]>50 for u in frame['U']])
    d0=np.linalg.norm(starts[:,None,:]-pos[None,:,:],axis=-1)
    d20=np.linalg.norm(endpoints[:,None,:]-pos[None,:,:],axis=-1)
    base=np.linalg.norm(pos-np.array([0,50]),axis=-1)<=15
    covered0=(np.any((d0<=12)&alive[:,None],axis=0)|base)
    covered20=(np.any((d20<=12)&alive[:,None],axis=0)|base)
    commands={pid:c for c in plan.get('people',[]) for pid in c['person_ids']}
    pr=[]
    for i,p in enumerate(people):
        c=commands.get(p[0]);task=c['task'] if c else 'inherit';target=(c or {}).get('target')
        xy=np.asarray(target if target is not None else p[1:3],float)
        old=np.asarray(p[7] if p[7] is not None else p[1:3],float)
        row=[*list(pos[i]/100),min(p[4]/600,1),float(p[3]),
            *[float(p[5]==x) for x in PTASK],
            float(p[6] in ['completed','expired','holding']),float(p[6] in ['blocked','waiting_information']),
            *list((old-pos[i])/100),(p[8] or 0)/600,float(p[9]),
            *[float(task==x) for x in ['inherit']+PTASK],float(target is not None),
            *list((xy-pos[i])/100),((c or {}).get('valid_for_ticks',300)/600 if c else 0),
            *[float((c or {}).get('approach_sector','any')==x) for x in SECTORS],
            float(covered0[i]),float(covered20[i]),float(d20[:,i].min()/150)]
        waypoints=(c or {}).get('waypoints',[])
        for k in range(8):
            row += ([1.,waypoints[k][0]/100,waypoints[k][1]/100] if k<len(waypoints) else [0.,0.,0.])
        pr.append(row)
    g=np.asarray([covered0.mean(),covered20.mean(),np.mean(covered0&~covered20),np.mean(~covered0&covered20),
        sum(o.task==1 for o in orders)/4,sum(o.task==2 for o in orders)/4,
        sum(o.task==0 for o in orders)/4,
        len(commands)/10,len(frame['F'])/10,sum(x[2] for x in frame['F'])/500],np.float32)
    return np.asarray(rows,np.float32),np.asarray(pr,np.float32),g

def encode(request,arrival,plan,elapsed):
    assert elapsed==arrival['t']-request['t']
    r=summary(request);a=summary(arrival)
    context=np.concatenate([r,a,a-r,np.asarray([elapsed/40,(elapsed-request['delay_prediction']['mean'])/40,
        float(elapsed>request['delay_prediction']['p90']),(600-arrival['t'])/600],np.float32)])
    ca=candidate(arrival,dict(uavs=arrival['rl'],people=[]))
    cb=candidate(arrival,plan)
    arrays=[context]+[np.stack([x,y]) for x,y in zip(ca,cb)]
    assert all(np.isfinite(x).all() for x in arrays)
    return tuple(np.clip(x,-3,3).astype(np.float32) for x in arrays)

def batch(examples):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*examples))

class ActionValue(nn.Module):
    def __init__(self,shapes):
        super().__init__();self.shapes=shapes
        self.context=nn.Sequential(nn.Linear(shapes[0][-1],48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.uav=nn.Sequential(nn.Linear(shapes[1][-1],32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.person=nn.Sequential(nn.Linear(shapes[2][-1],32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(24+48+48+shapes[3][-1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,context,uav,person,global_):
        u=self.uav(uav);p=self.person(person)
        z=torch.cat([self.context(context)[:,None].expand(-1,2,-1),u.mean(2),u.max(2).values,
            p.mean(2),p.max(2).values,global_],dim=-1)
        q=self.head(z)
        # Directly fit the paired advantage; the common fire-difficulty offset cancels.
        return q[:,1]-q[:,0]

class Policy:
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=False);self.models=[];self.config=ck['policy']
        for weights in ck['models']:
            model=ActionValue(ck['shapes']);model.load_state_dict(weights);model.eval();self.models.append(model)
        self.metadata=ck
    def decide(self,request,arrival,plan,elapsed):
        xx=batch([encode(request,arrival,plan,elapsed)])
        with torch.no_grad():values=np.array([m(*xx)[0].numpy()*10 for m in self.models])
        scores=values.mean(-1);mean=float(scores.mean());std=float(scores.std())
        reject=mean+self.config['uncertainty']*std < -self.config['margin']
        return int(not reject),dict(advantage_accept=mean,ensemble_std=std,member_values=values.tolist(),
            margin=self.config['margin'],uncertainty=self.config['uncertainty'],calibrated_probability=False)
