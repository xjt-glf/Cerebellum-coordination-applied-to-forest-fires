"""Low-capacity, public geometric action-value features and ridge value fitting.

No rules select an action here. All action-value coefficients are fitted to
counterfactual environment returns. Explore/patrol remain the same task label.
"""
import numpy as np
import torch
from torch import nn
from .value_model import candidate
from .model import PADS
from lowlevel.task_spec import UavOrder

def features(request,arrival,plan,elapsed):
    people=arrival['P'];uavs=arrival['U'];pos=np.array([p[1:3] for p in people],float)
    fires=np.array([c[:2] for c in arrival['F']],float).reshape(-1,2)
    d_fire=np.linalg.norm(pos[:,None]-fires[None,:],axis=-1).min(1) if len(fires) else np.full(10,200.)
    near=np.exp(-d_fire/20);active=np.array([p[5] in ['move','contain'] and p[6] not in ['completed','expired','holding'] for p in people],float)
    fresh=np.exp(-np.array([p[4] for p in people])/100)
    rows=[]
    for pl in [dict(uavs=arrival['rl'],people=[]),plan]:
        u,p,g=candidate(arrival,pl);orders=[UavOrder.from_llm_json(o) for o in pl['uavs']]
        # Coordinates are already public, including stale positions when disconnected.
        ends=[];targets=[]
        for now,o in zip(uavs,orders):
            start=np.array(now[1:3],float);xy=o.target
            if xy is None and o.task==1:
                person=next((z for z in people if z[0]==o.rescuer_id),None)
                if person:xy=person[1:3]
            if xy is None and o.task==2:xy=PADS[np.argmin(np.max(np.abs(PADS-start),axis=1))]
            xy=np.array(start if xy is None else xy,float);targets.append(xy)
            ends.append(start+np.clip(xy-start,-20,20) if now[3]>50 else start)
        ends=np.asarray(ends);targets=np.asarray(targets);energy=np.array([z[3]/600 for z in uavs]);alive=energy>50/600
        base=np.linalg.norm(pos-[0,50],axis=1)<=15
        dist=np.linalg.norm(ends[:,None]-pos[None,:],axis=-1)
        cov=(np.any((dist<=12)&alive[:,None],axis=0)|base).astype(float)
        relay=np.array([o.task==1 for o in orders],float);charge=np.array([o.task==2 for o in orders],float)
        explore=1-relay-charge;start=np.array([z[1:3] for z in uavs]);trip=np.max(abs(targets-start),axis=1)/100
        home=np.min(np.max(abs(PADS[None,:,:]-targets[:,None,:]),axis=-1),axis=1)/100
        margin=energy-(trip+home)*250/600
        target_fire=np.linalg.norm(targets[:,None]-fires[None,:],axis=-1).min(1) if len(fires) else np.full(4,200.)
        observed=np.exp(-target_fire/15)
        unknown=[]
        for xy in targets:
            k=min(4,max(0,int(xy[0]//20)))*5+min(4,max(0,int(xy[1]//20)))
            cell=next((x for x in arrival['R'] if x[0]==k),None);unknown.append(cell[1]/400 if cell else 0)
        commands={pid:c for c in pl.get('people',[]) for pid in c['person_ids']}
        auto_release=move=contain=hold=move_distance=move_fire=waypoint_distance=0.
        for person in people:
            c=commands.get(person[0]);
            if not c:continue
            task=c['task'];auto_release+=task=='auto' and person[6] in ['completed','expired','holding']
            move+=task=='move';contain+=task=='contain';hold+=task in ['hold','retreat']
            xy=np.array(c.get('target') or person[1:3]);move_distance+=np.linalg.norm(xy-person[1:3])/150
            move_fire+=np.exp(-(np.linalg.norm(fires-xy,axis=1).min() if len(fires) else 200)/20)
            route=[person[1:3]]+c.get('waypoints',[])+[xy]
            waypoint_distance+=sum(np.linalg.norm(np.asarray(b)-a) for a,b in zip(route,route[1:]))/150
        z=np.array([cov.mean(),np.mean(cov*near),np.mean(cov*active),np.mean(cov*fresh),
            np.mean(np.minimum(dist.min(0)/30,2)),relay.mean(),charge.mean(),explore.mean(),
            np.mean(charge*(1-energy)),np.mean(charge*(energy>.9)),np.mean(relay*energy),
            np.mean(trip),np.mean(np.maximum(-margin,0)),np.min(margin),
            np.mean(explore*np.asarray(unknown)),np.mean(explore*observed),
            np.mean(relay*trip),np.mean(charge*trip),
            auto_release/10,move/10,contain/10,hold/10,move_distance/10,move_fire/10,waypoint_distance/10],float)
        # Low-rank interactions express context-dependent value without a large MLP.
        urgency=min(sum(c[2] for c in arrival['F'])/250,2)
        mission=active.mean();remaining=(600-arrival['t'])/600;age=elapsed/40
        rows.append(np.concatenate([z,z[:18]*urgency,z[:18]*remaining,z[[0,1,2,8,9,14,15,18,19,20]]*age,
            z[[0,1,2,5,10,16]]*mission]))
    return np.asarray(rows,np.float32)

class CompactValue(nn.Module):
    def __init__(self,n):
        super().__init__();self.head=nn.Linear(n,2,bias=False)
        self.register_buffer('scale',torch.ones(n))
    def forward(self,x):
        q=self.head(x/self.scale);return q[:,1]-q[:,0]

class CompactPolicy:
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=False);self.metadata=ck;self.config=ck['policy'];self.models=[]
        for w in ck['models']:
            m=CompactValue(ck['features']);m.load_state_dict(w);m.eval();self.models.append(m)
    def decide(self,request,arrival,plan,elapsed):
        x=torch.from_numpy(features(request,arrival,plan,elapsed))[None]
        with torch.no_grad():v=np.array([m(x)[0].numpy() for m in self.models])
        z=v.mean(-1);mean=float(z.mean());std=float(z.std());reject=mean+self.config['uncertainty']*std < -self.config['margin']
        return int(not reject),dict(advantage_accept=mean,ensemble_std=std,member_values=v.tolist(),**self.config,calibrated_probability=False)
