"""World-balanced local return distribution for safe deviations from an incumbent."""
from collections import defaultdict
import numpy as np

from . import future_value as previous, regime
from .runtime import ROOT,read,atomic,digest
from .geometry import NAMES
from .value import Policy as ParentPolicy
from .risk_pairs import raw_score

VERSION='paired_local_risk_v5'
FIELDS=['public_0','public_2','public_4','public_5','public_10','contain','fire_absent_now',
        'inherited_work','goal_shift','overlap_with_old_goal','share_interrupted','goal_to_current_fire',
        'new_goal_fire_change','travel_to_requested_goal','staff_spread']
COLS=[NAMES.index(k) for k in FIELDS]


def project(x,proposal):
    v=np.asarray(x)[COLS]
    return np.r_[proposal/20.,v]


def library(rows):
    points=np.array([project(z['x'],z['proposal_score']) for z in rows])
    return dict(points=points,seeds=np.array([z['seed'] for z in rows]),
                gains=np.array([z['gains'] for z in rows]),
                scale=np.maximum(np.std(points,axis=0),.18))


def neighbors(lib,x,score,exclude=None):
    point=project(x,score)
    same=(lib['points'][:,6]>=.5)==(point[6]>=.5)  # containment share
    if exclude is not None:same &= lib['seeds']!=exclude
    ds=np.mean(np.minimum(abs((lib['points']-point)/lib['scale']),3.)**2,axis=1)**.5
    near=[];seen=set()
    for i in np.argsort(ds,kind='stable'):
        s=int(lib['seeds'][i])
        if not same[i] or s in seen:continue
        near.append((float(ds[i]),lib['gains'][i]));seen.add(s)
        if len(near)==5:break
    return near


def decision(x,score,near,pars):
    k,pessimism,margin,radius,incumbent_check=pars
    base=regime.should_veto(x,score,previous.incumbent())
    if round(x[2]*600)>240:return base
    if score<=-5 or len(near)<k:return base
    distances=np.array([d for d,g in near[:k]])
    sampled=np.array([g for d,g in near[:k]])
    if distances[-1]>radius:return base
    # One equal vote per distinct wildfire world, with all three paired futures.
    # The lower quartile estimates a local bad outcome in burned cells.
    low=np.quantile(sampled,.25)
    mid=float(np.mean(sampled))
    lower=float((1-pessimism)*mid+pessimism*low)
    if base:return not (incumbent_check and lower < -margin)
    return lower>margin


def result(cases,pars):
    selected=[];worlds=defaultdict(list)
    for (s,b),series in cases.items():
        chosen=next((z for z in series if decision(z['x'],z['proposal_score'],z['near'],pars)),None)
        g=np.array(chosen['gains']) if chosen else np.array([0.])
        worlds[s].append(float(g.mean()))
        if chosen:
            selected.append(dict(seed=s,band=b,arrival=chosen['arrival'],gains=g.tolist(),
                  added=not regime.should_veto(chosen['x'],chosen['proposal_score'],previous.incumbent())))
    means=np.array([np.mean(vals) for vals in worlds.values()])
    harmed=sum(np.mean(z['gains'])<0 for z in selected)
    add_help=len({z['seed'] for z in selected if z['added'] and min(z['gains'])>0})
    add_harm=sum(np.mean(z['gains'])<0 for z in selected if z['added'])
    adverse=max([0.]+[-float(np.mean(z['gains'])) for z in selected])
    return dict(help_worlds=len({z['seed'] for z in selected if np.mean(z['gains'])>0}),
                novel_stable_help_worlds=add_help,novel_harm=int(add_harm),harmed=int(harmed),
                original_harms=int(sum(z['gains'][0]<0 for z in selected)),
                worst_mean_loss=adverse,mean_gain=float(means.mean()),se=float(means.std(ddof=1)/np.sqrt(len(means))),
                selected=selected)


def fit():
    cases=previous.load_cases()
    rows=[z for rs in cases.values() for z in rs if z['arrival']<=240]
    lib=library(rows)
    for (s,b),series in cases.items():
        train=[z for z in rows if z['seed']!=s]
        fold=library(train)
        for z in series:
            z['near']=neighbors(fold,z['x'],z['proposal_score']) if z['arrival']<=240 else []
    trials=[]
    for k in (3,5):
        for tail in (.5,.8,1.):
            for margin in (6.,15.,25.):
                for radius in (.55,.85,1.2):
                    for protect in (True,False):
                        pars=(k,tail,margin,radius,protect);d=result(cases,pars)
                        if d['novel_stable_help_worlds']<2:continue
                        rank=(d['novel_harm']==0 and d['original_harms']==0,
                              d['novel_harm']==0,-d['harmed'],
                              d['mean_gain']-d['se']-.30*d['worst_mean_loss'],
                              -d['original_harms'],radius*-1,margin,k)
                        trials.append((rank,pars,d))
    if not trials:raise ValueError('Insufficient cross-world support for extending the incumbent')
    _,pars,info=max(trials,key=lambda row:row[0])
    path=ROOT/'models'/f'{VERSION}.npz'
    bundle=dict(**lib,parameters=np.array(pars,float))
    if path.with_suffix('.json').exists():raise FileExistsError(path)
    if path.exists():
        with np.load(path,allow_pickle=False) as staged:
            assert set(staged.files)==set(bundle) and all(np.array_equal(staged[k],v) for k,v in bundle.items())
    else:np.savez_compressed(path,**bundle)
    atomic(path.with_suffix('.json'),dict(version=VERSION,family='local_return_distribution',sha256=digest(path),
        parent=digest(previous.PARENT_FILE),incumbent=digest(previous.REGIME_FILE),parameters=pars,fields=FIELDS,
        training_worlds=sorted({s for s,b in cases}),training_anchors=len(rows),grouped_oof=info,
        independent_seeds=list(previous.CALIBRATION),calibration_passed=False,calibration_state='pending'))


class Policy:
    def __init__(self,path):
        meta=read(path.with_suffix('.json'))
        assert meta['parent']==digest(previous.PARENT_FILE) and meta['incumbent']==digest(previous.REGIME_FILE)
        self.base=ParentPolicy(previous.PARENT_FILE)
        with np.load(path,allow_pickle=False) as b:
            self.lib={k:b[k] for k in ('points','scale','gains','seeds')}
            k,tail,margin,radius,flag=b['parameters']
            self.pars=(int(k),tail,margin,radius,bool(flag))
        self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        g=raw_score(self.base,x)
        nb=neighbors(self.lib,x,g) if g>-5 and round(x[2]*600)<=240 else []
        veto=bool(decision(x,g,nb,self.pars))
        self.used=veto
        return not veto,dict(probability_accept=float(not veto),proposal_score=g,veto_budget_remaining=int(not veto),
                             supported_neighbor_worlds=len(nb))


if __name__=='__main__':fit()
