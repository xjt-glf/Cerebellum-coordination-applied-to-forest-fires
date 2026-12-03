"""Assess whether a delivered plan still fits the fire and the personnel it directs."""
from statistics import mean
import numpy as np

from . import staleness as prior, geometry
from .validity import cases,stage,features,fit
from .runtime import ROOT, read, atomic, digest

VERSION='critical_plan_validity_v14'
OUT=ROOT/'plan_validity_v14'
CHECKPOINT=ROOT/'models'/f'{VERSION}.npz'
STAGES=('unseen_opening','aligned_containment','public_change','other')
TEST=prior.TEST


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
    bundles=[]
    for j in range(len(STAGES)):
        in_stage=stage_ids==j
        for world in np.unique(seed[in_stage]):
            train=in_stage & (seed!=world)
            hold=in_stage & (seed==world)
            oof[hold]=prior.predict(fit(x[train],y[train],seed[train],quality[train]),x[hold])
        bundles.append(fit(x[in_stage],y[in_stage],seed[in_stage],quality[in_stage]))
    params=[];metrics=[]
    for j in range(len(STAGES)):
        ids=stage_ids==j; selected=[]
        candidates=[]
        # With no observable fire change, or with an aligned suppression plan,
        # do not turn the old delay-based proposal into independent evidence.
        for weight in (.5,1.25,2.):
            for credit in ((0.,) if j==1 else (0.,15.,30.,45.,60.)):
                for margin in (0.,8.,16.,28.,float('inf')):
                    settings=(weight,credit,margin)
                    chosen=ids&(net(oof,parent,settings)>0)
                    if chosen.any() and len(set(seed[chosen]))<3:continue
                    reward=y[:,0]-.9*np.maximum(0.,y[:,1]-10)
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
    c,d,w=(np.stack(z) for z in zip(*bundles))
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
        pred=prior.predict(tuple(block[j] for block in self.model),features(x)[None])
        score=float(net(pred,int(proposes),self.pars[j])[0])
        return score<=0,dict(context=STAGES[j],v7_proposes_veto=proposes,estimated_gain=float(pred[0,0]),
                              estimated_downside=float(pred[0,1]),decision_margin=score if np.isfinite(score) else None)


if __name__=='__main__':train()
