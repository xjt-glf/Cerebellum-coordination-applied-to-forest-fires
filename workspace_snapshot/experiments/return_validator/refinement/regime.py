"""Fit an interpretable latency and suppression cost to the measured return of a veto."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from .runtime import ROOT,read,atomic,digest
from .risk_pairs import RISK,job,jobs as trained_jobs,raw_score,VETO_FLOOR
from .geometry import NAMES
from .value import Policy as ValuePolicy,VERSION as FIRST

VERSION='latency_protected_v3'
NEW_CAL=tuple(range(18327401,18327409))
CONTAIN=NAMES.index('contain')
NO_FIRE=NAMES.index('fire_absent_now')


def calibration_jobs():
    return [(s,b) for i,s in enumerate(NEW_CAL) for b in (-1,i%2,2+i%3)]


def should_veto(x,gain,pars):
    threshold,latency,forecast_weight,protected,known=pars
    # Use elapsed network time and the earlier public forecast; both available on receipt.
    delay=round(float(x[0])*50)
    forecast=float(x[0]-x[1])*50
    effective=(1-forecast_weight)*delay+forecast_weight*forecast
    targeted=float(x[CONTAIN])*(1-float(x[NO_FIRE]) if known else 1.)
    return gain>threshold and effective>=latency+protected*targeted


def outcome(episodes,pars):
    cases=[];seeds=defaultdict(list)
    for (s,b),series in episodes.items():
        step=next((r for r in series if should_veto(r['x'],r['proposal_score'],pars)),None)
        g=step['gain'] if step else 0
        cases.append((s,b,g,step is not None));seeds[s].append(g)
    v=np.array([np.mean(g) for g in seeds.values()])
    worst=max([-g for _,_,g,_ in cases]+[0])
    return dict(worlds=len(seeds),episodes=len(cases),help_worlds=len({s for s,b,g,a in cases if g>0}),
        harmed=sum(g<0 for s,b,g,a in cases),helped=sum(g>0 for s,b,g,a in cases),worst_loss=worst,
        vetoed=sum(a for s,b,g,a in cases),mean_gain=float(v.mean()),scene_se=float(v.std(ddof=1)/np.sqrt(len(v))),
        gains=[[s,b,g] for s,b,g,a in cases if a])


def fit():
    # Development set includes the former calibration worlds. The next 8 are untouched.
    eps={k:read(RISK/f'{k[0]}_{k[1]}'/'returns.json') for k in trained_jobs()}
    selected=[]
    for th in (0.,8.,16.):
        for wait in (5.,10.,15.,20.,25.,30.):
            for w in (0.,.5):
                for cost in (0.,15.,50.):
                    for known in ((False,True) if cost else (False,)):
                        pars=[th,wait,w,cost,known]
                        d=outcome(eps,pars)
                        if d['help_worlds']<3:continue
                        # Feasibility first, then downside-averse scene-level mean return.
                        rank=(d['harmed']==0,d['mean_gain']-1.4*d['scene_se']-.75*d['worst_loss'],
                              d['help_worlds'],-w,-cost,wait)
                        selected.append((rank,pars,d))
    if not selected:raise RuntimeError('No active model with support in at least three training worlds')
    rank,pars,d=max(selected,key=lambda v:v[0])
    model=ROOT/'models'/f'{VERSION}.npz'
    if model.exists():raise FileExistsError(model)
    np.savez_compressed(model,parameters=np.array(pars,float))
    atomic(model.with_suffix('.json'),dict(version=VERSION,family='monotone_stopping_policy',sha256=digest(model),
          parent=digest(ROOT/'models'/f'{FIRST}.npz'),method='Constrained offline policy improvement over paired terminal returns. Learned a latency boundary, a suppression opportunity cost and value margin.',
          parameters=pars,parameter_names=['value_margin','base_latency_boundary','weight_on_request_forecast','extra_required_latency_if_containment','use_current_observed_fire'],
          development=d,development_seeds=sorted({s for s,b in eps}),restricted_candidate_count=len(selected),
          calibration_passed=False,calibration_state='pending',calibration_worlds=list(NEW_CAL)))


def calibrate():
    p=ROOT/'models'/f'{VERSION}.json';meta=read(p)
    assert meta['sha256']==digest(p.with_suffix('.npz'))
    eps={k:read(RISK/f'{k[0]}_{k[1]}'/'returns.json') for k in calibration_jobs()}
    result=outcome(eps,meta['parameters'])
    meta.update(calibration=result,calibration_state='completed',
                calibration_passed=result['harmed']==0 and result['help_worlds']>=2)
    atomic(p,meta)
    return meta


class Policy:
    def __init__(self,path):
        self.base=ValuePolicy(ROOT/'models'/f'{FIRST}.npz')
        meta=read(path.with_suffix('.json'))
        assert meta['parent']==digest(ROOT/'models'/f'{FIRST}.npz')
        with np.load(path,allow_pickle=False) as z:self.parameters=z['parameters'].tolist()
        self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        g=raw_score(self.base,x)
        veto=should_veto(x,g,self.parameters)
        self.used=bool(veto)
        return not veto,dict(probability_accept=float(not veto),proposal_score=g,veto_budget_remaining=1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','collect','calibrate']);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    if a.mode=='fit':fit()
    elif a.mode=='calibrate':print(calibrate()['calibration'])
    else:
        with ProcessPoolExecutor(a.workers) as pool:list(pool.map(job,calibration_jobs()))
