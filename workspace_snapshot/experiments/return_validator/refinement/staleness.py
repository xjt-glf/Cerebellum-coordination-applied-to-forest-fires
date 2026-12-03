"""Learn to identify consequential loss of plan validity at delivery."""
from collections import defaultdict
import numpy as np

from . import (deployment_value, first_arrival, geometry, precision_option,
               small)
from .runtime import ROOT, read, atomic, digest
from .risk_pairs import RISK
from .. import common

VERSION = 'consequential_staleness_v12'
OUT = ROOT / 'staleness_v12'
CHECKPOINT = ROOT / 'models' / f'{VERSION}.npz'
V7 = ROOT / 'models' / f'{first_arrival.VERSION}.npz'
TEST = tuple(range(18427501,18427509))
COLUMNS = ['public_0','public_2','public_5','public_6','public_12','public_13','fire_absent_at_request',
           'fire_absent_now','public_3','crew_covered','crew_observation_age',
           'contain','move','inherited_work','old_front_displacement','goal_to_current_fire',
           'travel_to_requested_goal','nearest_reported_fire','overlap_with_old_goal',
           'new_goal_fire_change','share_unstaffed_observed_fire','share_diverted_from_known_fire',
           'public_65','public_66','public_70','public_79']
INDEX = {name:i for i,name in enumerate(geometry.NAMES)}


def context(x):
    if x[INDEX['fire_absent_now']]:
        return 0
    if x[INDEX['contain']] >= .5:
        return 1
    return 2


def features(x):
    x=np.asarray(x)
    stage=context(x)
    delay=x[0]
    remaining=1-x[2]
    newly_reported=x[INDEX['fire_absent_at_request']] and stage!=0
    return np.r_[x[[INDEX[k] for k in dict.fromkeys(COLUMNS)]], np.eye(3)[stage],
                 delay*np.eye(3)[stage], remaining*np.eye(3)[stage], newly_reported,
                 (delay*newly_reported), (x[INDEX['old_front_displacement']]*x[INDEX['contain']])]


def cases():
    sources=deployment_value.training_rows()
    extra=[read(p) for p in (ROOT/'sensing_route_training').glob('*/rewards.json')]
    cohorts=[sources['crew'],sources['opening'],extra]
    for location,pattern in [('future_training','*/returns.json'),('first_arrival_training','*/pair.json')]:
        for p in (ROOT/location).glob(pattern):
            q=read(p)
            cohorts.append(q if isinstance(q,list) else [q])
    unique={}
    for group in cohorts:
        for row in group:
            if 'x' not in row:
                ref = read(RISK / f"{row['seed']}_{row['band']}" / 'reference/decisions.json')
                match = next(z for z in ref if z.get('arrival') == row['arrival'] and z['hash'] == row['hash'])
                row = dict(row, x=match['x'])
            key=(row['seed'],row['band'],row['arrival'],row['hash'])
            if key in unique:
                assert row['gains']==unique[key]['gains']
            unique[key]=row
    result=list(unique.values())
    assert not ({r['seed'] for r in result} & (set(TEST)|set(common.SEEDS)|set(range(18427101,18427600))|set(range(18327601,18327609))))
    return result


def fit(x,gains,seeds):
    _,ids,count=np.unique(seeds,return_inverse=True,return_counts=True)
    weight=1/count[ids];weight*=len(weight)/sum(weight)
    center=np.average(x,axis=0,weights=weight)
    scale=np.maximum(.12,np.sqrt(np.average((x-center)**2,axis=0,weights=weight)))
    phi=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-3,3)]
    gains=np.clip(gains,-180,180)
    y=np.c_[gains.mean(1), np.maximum(-gains,0).mean(1)]
    coef=np.linalg.solve(phi.T@(weight[:,None]*phi)+np.diag([.1]+[16.]*(phi.shape[1]-1)),phi.T@(weight[:,None]*y))
    return center,scale,coef


def predict(bundle,x):
    center,scale,coef=bundle
    phi=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-3,3)]
    return phi@coef


def decision(pred,v7,weight,margin,credit):
    mean,downside=np.asarray(pred).T
    return mean-weight*np.maximum(downside,0)+credit*v7>margin


def train():
    OUT.mkdir(exist_ok=True)
    register=dict(version=VERSION,holdout_seeds=list(TEST),profiles=list(small.PROFILES),repeats=[0,1],
          reference=[first_arrival.VERSION,'accept'],horizon=600,
          training='Deduplicated training-only same-receipt pairs. Fit mean benefit and downside by holding out entire wildfire worlds. Optimize cells protected, penalizing substantial harm. No rejection count or time cutoff objective.',
          deployment='V7 proposals supply a prior, then the learned return comparison can withdraw a veto or identify another consequential stale return. Evaluate every successful delivery. No artificial per-episode veto cap.',
          validity='Public request, receipt state, actual delay and command features only. Burn used for labels only. Older v7 confirmation and all previously reported validation panels excluded from training. Offline gains are one-veto counterfactuals. Multi-intervention effects require full episode testing.')
    p=OUT/'registration.json'
    if p.exists():assert read(p)==register
    else:atomic(p,register)
    rows=cases()
    x=np.array([features(r['x']) for r in rows]);g=np.array([r['gains'] for r in rows]);s=np.array([r['seed'] for r in rows])
    parent=first_arrival.Policy(V7)
    v7=[]
    for r in rows:
        parent.inc.used=False
        v7.append(not parent(r['x'][:len(geometry.NAMES)])[0])
    v7=np.array(v7,int)
    oof=np.zeros((len(s),2))
    for seed in np.unique(s):
        test=s==seed
        oof[test]=predict(fit(x[~test],g[~test],s[~test]),x[test])
    samples=[]
    for weight in (.25,.75,1.5):
        for margin in (0.,8.,16.,24.):
            for credit in (5.,12.,20.):
                fire=decision(oof,v7,weight,margin,credit)
                if len(set(s[fire]))<3:continue
                reward=np.clip(g,-180,180)
                # Assess impact by wildfire so repeated cases do not dominate, and
                # put an explicit cost on severe wrong vetoes at each sampled state.
                per_state=(reward.mean(1)-.65*np.maximum(-reward-20,0).mean(1))*fire
                by_world=np.array([per_state[s==seed].mean() for seed in np.unique(s)])
                hit=float(np.mean(g[fire]>0))
                utility=float(by_world.mean()-.75*by_world.std()/np.sqrt(len(by_world)))
                samples.append((utility,hit,(weight,margin,credit),fire))
    if not samples:raise RuntimeError('No active cross-fitted candidate')
    utility,hit,pars,fire=max(samples,key=lambda a:(a[0],a[1]))
    if CHECKPOINT.exists():raise FileExistsError(CHECKPOINT)
    center,scale,coef=fit(x,g,s)
    np.savez_compressed(CHECKPOINT,center=center,scale=scale,coef=coef,pars=pars)
    outcomes=lambda f:dict(cases=int(sum(f)),wins=int((g[f]>0).sum()),ties=int((g[f]==0).sum()),losses=int((g[f]<0).sum()),
                          mean=float(g[f].mean()) if any(f) else None)
    data=dict(version=VERSION,checkpoint=digest(CHECKPOINT),parent=digest(V7),samples=len(rows),worlds=len(set(s)),
              params=pars,utility=utility,crossfit=outcomes(fire),v7_receipt_rule=outcomes(v7.astype(bool)),
              training_worlds=sorted(set(map(int,s))),scope='Independent at every delivered plan.')
    atomic(OUT/'frozen.json',data);print(data,flush=True)


class Policy:
    def __init__(self):
        meta=read(OUT/'frozen.json')
        assert meta['checkpoint']==digest(CHECKPOINT) and meta['parent']==digest(V7)
        self.v7=first_arrival.Policy(V7)
        with np.load(CHECKPOINT,allow_pickle=False) as ck:
            self.model=tuple(ck[k] for k in ('center','scale','coef'))
            self.pars=ck['pars']

    def __call__(self,x):
        # Query v7 as a return-level signal. Its historical episode quota is not
        # an input to the new verifier.
        self.v7.inc.used=False
        proposes=not self.v7(x)[0]
        pred=predict(self.model,features(x)[None])[0]
        veto=bool(decision(pred,int(proposes),*self.pars))
        return not veto,dict(v7_proposes_veto=proposes,estimated_gain=float(pred[0]),
                             estimated_downside=float(pred[1]),source='staleness' if veto else 'adopt')


if __name__=='__main__':train()
