"""Pessimistic offline action-value improvement using repeated conditional returns."""
from functools import lru_cache
from collections import defaultdict

import numpy as np

from . import regime
from .future_pairs import COHORT, OUT
from .geometry import NAMES
from .risk_pairs import RISK, raw_score
from .runtime import ROOT, read, atomic, digest
from .value import Policy as ParentPolicy, VERSION as PARENT

VERSION='repeated_future_value_v4'
PARENT_FILE=ROOT/'models'/f'{PARENT}.npz'
REGIME_FILE=ROOT/'models'/f'{regime.VERSION}.npz'
CALIBRATION=tuple(range(18327501,18327509))
PUBLIC_COLS=['public_0','public_2','public_4','public_10','public_5','commanded','contain',
             'inherited_work','goal_shift','goal_to_current_fire','travel_to_requested_goal',
             'fire_absent_now','share_interrupted','overlap_with_old_goal','new_goal_fire_change']
IDX=[NAMES.index(k) for k in PUBLIC_COLS]


def features(x,score):
    z=np.asarray(x)[IDX]
    return np.r_[score/20.,z,z[0]*z[6],z[7]*z[13],z[6]*z[9]]


def load_cases():
    cases={}
    for s,b in COHORT:
        series=read(RISK/f'{s}_{b}'/'returns.json')
        extra=read(OUT/f'{s}_{b}'/'returns.json')
        repeated={(z['arrival'],z['hash']):z['gains'] for z in extra}
        for row in series:
            row['gains']=repeated.get((row['arrival'],row['hash']),[row['gain']])
            assert row['gains'][0]==row['gain']
            if row['arrival']<=240:assert len(row['gains'])==3
        cases[s,b]=series
    return cases


def fit_value(rows):
    x=np.asarray([features(r['x'],r['proposal_score']) for r in rows],float)
    ys=[np.asarray(r['gains'],float) for r in rows]
    y=np.array([[g.mean(),np.maximum(-g,0).mean()] for g in ys])
    world_counts=defaultdict(int)
    for r in rows:world_counts[r['seed']]+=1
    w=np.array([1/world_counts[r['seed']] for r in rows])
    w*=len(w)/w.sum()
    center=np.average(x,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=w)),.14)
    z=np.column_stack([np.ones(len(x)),np.clip((x-center)/scale,-3,3)])
    reg=np.diag([.05]+[12.]*(z.shape[1]-1))
    weights=np.linalg.solve(z.T@(w[:,None]*z)+reg,z.T@(w[:,None]*y))
    return center,scale,weights


def estimate(bundle,x,score):
    center,scale,weights=bundle
    z=np.r_[1.,np.clip((features(x,score)-center)/scale,-3,3)]
    mu,down=z@weights
    return float(mu),float(max(0,down))


@lru_cache(maxsize=1)
def incumbent():
    meta=read(REGIME_FILE.with_suffix('.json'))
    assert meta['sha256']==digest(REGIME_FILE) and meta['parent']==digest(PARENT_FILE)
    with np.load(REGIME_FILE,allow_pickle=False) as z:
        return tuple(z['parameters'].tolist())


def decision(x,proposal,pred,pars):
    mode,risk,margin=pars
    old=regime.should_veto(x,proposal,incumbent())
    early=round(x[2]*600)<=240
    if not early:return old
    safe=proposal>-5 and pred[0]-risk*pred[1]>margin
    if mode=='add':return old or safe
    if mode=='filter':return old and safe
    if mode=='value':return safe
    raise ValueError(mode)


def profile(cases,pars,which):
    worlds=defaultdict(list);selected=[]
    for (s,b),series in cases.items():
        hit=next((r for r in series if decision(r['x'],r['proposal_score'],r[which],pars)),None)
        gs=hit['gains'] if hit else [0.]
        g=float(np.mean(gs))
        worlds[s].append(g)
        if hit:selected.append(dict(seed=s,band=b,arrival=hit['arrival'],gains=gs,mean=g))
    v=np.array([np.mean(z) for z in worlds.values()])
    worst=max([0.,*[-z['mean'] for z in selected]])
    return dict(worlds=len(worlds),help_worlds=len({r['seed'] for r in selected if r['mean']>0}),
                harmed=sum(z['mean']<0 for z in selected),vetoes=len(selected),
                original_harms=sum(z['gains'][0]<0 for z in selected),
                worst_mean_loss=worst,mean_gain=float(v.mean()),se=float(v.std(ddof=1)/np.sqrt(len(v))),
                selected=selected)


def fit():
    cases=load_cases()
    rows=[r for series in cases.values() for r in series if r['arrival']<=240]
    seeds=sorted({r['seed'] for r in rows})
    for s in seeds:
        bundle=fit_value([r for r in rows if r['seed']!=s])
        for r in rows:
            if r['seed']==s:r['oof']=estimate(bundle,r['x'],r['proposal_score'])
    full=fit_value(rows)
    for series in cases.values():
        for r in series:
            r['fit']=estimate(full,r['x'],r['proposal_score']) if r['arrival']<=240 else (0.,0.)
            if r['arrival']>240:r['oof']=(0.,0.)
    candidates=[]
    for mode in ('filter','add','value'):
        for risk in (.5,1.,2.):
            for margin in (0.,5.,15.,25.):
                pars=(mode,risk,margin)
                a=profile(cases,pars,'oof');b=profile(cases,pars,'fit')
                if min(a['help_worlds'],b['help_worlds'])<2:continue
                utility=min(z['mean_gain']-1.25*z['se']-.35*z['worst_mean_loss'] for z in (a,b))
                worst=max(z['harmed'] for z in (a,b))
                rank=(worst==0,utility,-worst,-max(z['original_harms'] for z in (a,b)),margin)
                candidates.append((rank,pars,a,b))
    if not candidates:raise RuntimeError('No active candidate supported by at least two training worlds')
    _,pars,a,b=max(candidates,key=lambda q:q[0])
    f=ROOT/'models'/f'{VERSION}.npz'
    if f.exists():raise FileExistsError(f)
    np.savez_compressed(f,center=full[0],scale=full[1],weights=full[2],mode=np.array(pars[0]),risk=pars[1],margin=pars[2])
    mixed=sum(min(r['gains'])<0<max(r['gains']) for r in rows)
    atomic(f.with_suffix('.json'),dict(version=VERSION,family='repeated_future_action_value',sha256=digest(f),
        parent=digest(PARENT_FILE),incumbent=digest(REGIME_FILE),training_worlds=sorted({s for s,b in cases}),early_repeated_anchors=len(rows),
        sign_reversals=mixed,parameters=pars,leave_one_world_out=a,training=b,
        calibration_passed=False,calibration_state='pending',calibration_worlds=list(CALIBRATION)))


class Policy:
    def __init__(self,path):
        self.base=ParentPolicy(PARENT_FILE)
        meta=read(path.with_suffix('.json'))
        assert meta['parent']==digest(PARENT_FILE) and meta['incumbent']==digest(REGIME_FILE)
        with np.load(path,allow_pickle=False) as z:
            self.bundle=tuple(z[k] for k in ('center','scale','weights'))
            self.pars=(str(z['mode'].item()),float(z['risk']),float(z['margin']))
        self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        score=raw_score(self.base,x)
        est=estimate(self.bundle,x,score)
        veto=bool(decision(x,score,est,self.pars))
        self.used=veto
        return not veto,dict(probability_accept=float(not veto),proposal_score=score,predicted_gain=est[0],
                             predicted_downside=est[1],veto_budget_remaining=int(not veto))


if __name__=='__main__':
    fit()
