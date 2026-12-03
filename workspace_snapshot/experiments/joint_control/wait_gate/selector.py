"""Fit a conditional wait selector from paired, full-horizon returns."""
import hashlib
import numpy as np
import torch
from ..three_action_model import candidate_summary
from ..fire_gate.planner import key

NAMES=['delay','accessible_fire','approach_coverage','active_crew_coverage','task_changes','orders_differ','low_energy','stale_telemetry']
def inputs(f):
    hold,local=(f['wait_candidates'][s] for s in ['QH','QR'])
    a,b=candidate_summary(f,hold),candidate_summary(f,local)
    return [f['delay_prediction']['mean']/50,min(sum(c[2] for c in f['F'] if any(c[3:]))/220,1.5),
        b[5]-a[5],b[7]-a[7],b[3]-a[3],sum(x!=y for x,y in zip(hold,local))/len(hold),
        sum(u[6]<125 for u in f['U'])/4,sum(p[4]>10 for p in f['P'])/10]

def fit(rows):
    x=np.asarray([r['features'] for r in rows])
    y=np.asarray([r['hold_burn']-r['rl_wait_burn'] for r in rows])
    # Robust ridge estimate of relative terminal return, in fire cells. Keep
    # outlying single scenes from dominating a small development panel.
    center=x.mean(axis=0);scale=x.std(axis=0).clip(.20,None)
    z=np.column_stack([np.ones(len(x)),(x-center)/scale])
    weights=np.ones(len(x))
    ridge=np.diag([2.]+[14.]*len(NAMES))
    for _ in range(12):
        coef=np.linalg.solve(z.T@(weights[:,None]*z)+ridge,z.T@(weights*y))
        error=np.abs(y-z@coef)
        weights=np.minimum(1.,20./np.maximum(error,1e-9))
    return dict(features=NAMES,center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),temperature=12.,max_shift=1.5)

def predicted(head,x):
    z=(np.asarray(x)-head['center'])/head['scale']
    return float(head['coef'][0]+z@head['coef'][1:])

class WaitSelector:
    def __init__(self,head,base_hash):
        self.head=head
        self.base_hash=base_hash
        self.policy_hash=key(dict(base_hash=base_hash,conditional_wait=head))
    def select(self,f,probs,original_action,seed,cycle):
        if min(float(probs[1]),float(probs[2]))==0:return original_action,probs
        mass=float(probs[1]+probs[2]);q=float(probs[2])/mass
        gain=predicted(self.head,inputs(f))
        shift=np.clip(gain/self.head['temperature'],-self.head['max_shift'],self.head['max_shift'])
        new_q=1/(1+np.exp(-(np.log(q/(1-q))+shift)))
        new=probs.clone();new[2]=mass*new_q;new[1]=mass-new[2]
        assert new[0]==probs[0] and abs(float(new.sum())-1)<1e-6
        if original_action==0:return 0,new
        # Randomize inside the interval of the original sampled wait action.
        # This preserves its distribution and gives monotone paired coupling.
        h=hashlib.sha256(f'wait-coupling:{seed}:{cycle}'.encode()).digest()
        u=(int.from_bytes(h[:8],'big')+.5)/2**64
        rank=u*q if original_action==2 else q+u*(1-q)
        return (2 if rank<new_q else 1),new
