"""Assess whether a delivered plan still fits the fire and the personnel it directs."""
from statistics import mean
import numpy as np

from . import staleness as prior, geometry
from .risk_pairs import RISK
from .runtime import ROOT, read, atomic, digest

VERSION='contextual_plan_validity_v13'
OUT=ROOT/'plan_validity_v13'
CHECKPOINT=ROOT/'models'/f'{VERSION}.npz'
I=prior.INDEX
STAGES=('unseen_opening','aligned_containment','public_change','other')
TEST=prior.TEST


def stage(x):
    # A recently delivered command can still be stale, and an old one can still
    # cover the same live front. Compare the command to the receipt observation.
    if x[I['fire_absent_now']]:
        return 0
    if (x[I['contain']] >= .5 and x[I['goal_to_current_fire']] <= .12 and
            (x[I['sectors_with_observed_access']]>0 or x[I['old_front_displacement']]<=.08)
            and not x[I['fire_absent_at_request']]):
        return 1
    if x[I['fire_absent_at_request']] or (x[I['old_front_displacement']]>=.12 or x[I['share_diverted_from_known_fire']]>=.3):
        return 2
    return 3


def cases():
    found={}
    def key(r):
        return tuple(r[k] for k in ('seed','band','arrival','hash'))
    for r in prior.cases():
        found[key(r)]=r
    for path in (ROOT/'training').glob('*/returns.json'):
        d=RISK/path.parent.name/'reference/decisions.json'
        if not d.exists():continue
        ref={(r.get('arrival'),r.get('hash')):r for r in read(d) if 'x' in r}
        for row in read(path):
            value=ref.get((row['arrival'],row['hash']))
            if value is None or key(row) in found:continue
            found[key(row)]=dict(row,x=value['x'],gains=[row['gain']])
    return list(found.values())


def features(x):
    extra=['commanded','fire_contact_eta','goal_shift','sectors_with_observed_access',
           'peak_front_staffing','share_completed_or_blocked','public_4','public_7']
    return np.r_[prior.features(x),np.asarray(x)[[I[k] for k in extra]],np.eye(4)[stage(x)]]


def fit(x,y,seed,confidence):
    world,idx=np.unique(seed,return_inverse=True)
    w=confidence/np.bincount(idx,weights=confidence)[idx]
    w*=len(w)/sum(w)
    center=np.average(x,axis=0,weights=w)
    scale=np.maximum(.12,np.sqrt(np.average((x-center)**2,axis=0,weights=w)))
    phi=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-3,3)]
    coef=np.linalg.solve(phi.T@(w[:,None]*phi)+np.diag([.05]+[14.]*(phi.shape[1]-1)),phi.T@(w[:,None]*y))
    return center,scale,coef


def net(pred,veto,coef):
    risk,credit,margin=coef
    return pred[:,0]-risk*np.maximum(0.,pred[:,1])+credit*veto-margin


def train():
    OUT.mkdir(exist_ok=True)
    rows=cases()
    y=np.array([(np.clip(r['gains'],-180,180).mean(),np.maximum(-np.clip(r['gains'],-180,180),0).mean()) for r in rows])
    x=np.array([features(r['x']) for r in rows])
    seed=np.array([r['seed'] for r in rows])
    stage_ids=np.array([stage(r['x']) for r in rows])
    quality=np.array([1 if len(r['gains'])>1 else .5 for r in rows])
    v7=prior.first_arrival.Policy(prior.V7); parent=[]
    for r in rows:
        v7.inc.used=False
        parent.append(not v7(r['x'][:len(geometry.NAMES)])[0])
    parent=np.array(parent,int)
    oof=np.zeros_like(y)
    for world in np.unique(seed):
        is_test=seed==world
        oof[is_test]=prior.predict(fit(x[~is_test],y[~is_test],seed[~is_test],quality[~is_test]),x[is_test])
    params=[];metrics=[]
    for j in range(len(STAGES)):
        ids=stage_ids==j; selected=[]
        candidates=[]
        # With no observable fire change, or with an aligned suppression plan,
        # do not turn the old delay-based proposal into independent evidence.
        for weight in (.75,1.5,2.5):
            for credit in ((0.,) if j<2 else (0.,8.,16.)):
                for margin in (0.,8.,16.,28.,float('inf')):
                    settings=(weight,credit,margin)
                    chosen=ids&(net(oof,parent,settings)>0)
                    if chosen.any() and len(set(seed[chosen]))<3:continue
                    reward=y[:,0]-.9*np.maximum(0.,y[:,1]-15)
                    gains=np.array([mean((reward*chosen)[ids&(seed==s)]) for s in sorted(set(seed[ids]))])
                    objective=float(gains.mean()-.75*gains.std()/np.sqrt(len(gains)))
                    candidates.append((objective,settings,chosen))
        _,settings,mask=max(candidates,key=lambda c:c[0]);params.append(settings)
        for r,f in zip(rows,mask):
            if f:selected.extend(r['gains'])
        metrics.append(dict(context=STAGES[j],train_anchors=int(ids.sum()),selected=int(mask.sum()),
                            win=sum(v>0 for v in selected),loss=sum(v<0 for v in selected),ties=selected.count(0),
                            mean_gain=mean(selected) if selected else None,worst=min(selected) if selected else None))
    if CHECKPOINT.exists():raise FileExistsError(CHECKPOINT)
    c,d,w=fit(x,y,seed,quality)
    np.savez_compressed(CHECKPOINT,center=c,scale=d,coef=w,pars=params)
    result=dict(version=VERSION,checkpoint=digest(CHECKPOINT),v7=digest(prior.V7),registered_seeds=list(TEST),
                rows=len(rows),worlds=len(set(seed)),later_than_240=sum(r['arrival']>240 for r in rows),
                settings=[[v if np.isfinite(v) else None for v in row] for row in params],crossfit=metrics,
                framing='Every return is scored. No deadline or intervention count cap. Uses actual delay, current public fire, relevance and accessibility of the command, and local alternative. Training only uses disjoint archived wildfire worlds with paired endpoint outcomes. Repeated service rewards have higher weight than single continuations.')
    atomic(OUT/'frozen.json',result);print(result,flush=True)


class Policy:
    def __init__(self):
        meta=read(OUT/'frozen.json')
        assert meta['checkpoint']==digest(CHECKPOINT) and meta['v7']==digest(prior.V7)
        self.v7=prior.first_arrival.Policy(prior.V7)
        with np.load(CHECKPOINT,allow_pickle=False) as ck:
            self.model=tuple(ck[k] for k in ('center','scale','coef'))
            self.pars=ck['pars']

    def __call__(self,x):
        self.v7.inc.used=False
        proposes=not self.v7(x)[0]
        j=stage(x)
        pred=prior.predict(self.model,features(x)[None])
        score=float(net(pred,int(proposes),self.pars[j])[0])
        return score<=0,dict(context=STAGES[j],v7_proposes_veto=proposes,estimated_gain=float(pred[0,0]),
                              estimated_downside=float(pred[0,1]),decision_margin=score if np.isfinite(score) else None)


if __name__=='__main__':train()
