"""Learn whether currently available local sensing routes justify rejecting a delayed plan."""
import numpy as np
from scipy.special import expit
from . import air_opportunities, air_contrast, air_pairs, geometry, precision_option
from .runtime import ROOT, read, atomic, digest

VERSION='selective_sensing_value_v11'
PARENT=ROOT/'models'/f'{precision_option.VERSION}.npz'
STORE=ROOT/'selective_v11'
IDX=[geometry.NAMES.index(s) for s in ('public_0','public_2','fire_absent_at_request','inherited_work',
         'nearest_reported_fire','crew_covered','share_unstaffed_observed_fire','overlap_with_old_goal')]


def features(x,extra):
    # These descriptors are shared by training replays and the deployed feature encoder.
    return np.r_[np.asarray(x)[IDX], extra]


def fit(rows):
    xs=np.array([r['v'] for r in rows])
    gains=np.array([r['gains'] for r in rows],float)
    seeds=np.array([r['seed'] for r in rows])
    _,inverse,count=np.unique(seeds,return_inverse=True,return_counts=True)
    w=1/count[inverse]
    center=np.average(xs,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((xs-center)**2,axis=0,weights=w)),.12)
    phi=np.column_stack([np.ones(len(xs)),np.clip((xs-center)/scale,-2.5,2.5)])
    # Bernoulli outcomes use every future, including zero as an unsuccessful veto.
    q=np.mean(gains>0,axis=1)
    penalty=np.diag([.25]+[3.]*(phi.shape[1]-1))
    beta=np.zeros(phi.shape[1])
    for _ in range(18):
        p=expit(phi@beta)
        h=phi.T@((w*p*(1-p))[:,None]*phi)+penalty
        step=np.linalg.solve(h,phi.T@(w*(p-q))+penalty@beta)
        beta-=step
        if np.max(abs(step))<1.e-8:break
    capped=np.clip(gains,-125.,125.)
    risk_targets=np.column_stack([capped.mean(1),np.maximum(-capped,0).mean(1)])
    regularization=np.diag([.05]+[10.]*(phi.shape[1]-1))
    value=np.linalg.solve(phi.T@(w[:,None]*phi)+regularization,phi.T@(w[:,None]*risk_targets))
    return dict(center=center,scale=scale,beta=beta,value=value)


def predict(bundle,v):
    x=np.r_[1.,np.clip((v-bundle['center'])/bundle['scale'],-2.5,2.5)]
    expected,harm=x@bundle['value']
    return float(expit(x@bundle['beta'])),float(expected-max(0.,harm))


def choose(predictions):
    options=[]
    for cut in (.55,.65,.75,.85):
        fired=[r for r,p,net in predictions if p>=cut and net>0]
        groups={s:np.array([g for r in fired if r['seed']==s for g in r['gains']])
                for s in {r['seed'] for r in fired}}
        if len(groups)<3:continue
        hit=float(np.mean([np.mean(v>0) for v in groups.values()]))
        stable=sum(v.min()>0 for v in groups.values())
        worst=min(v.mean() for v in groups.values())
        avg=float(np.mean([v.mean() for v in groups.values()]))
        valid=bool(hit>=.75 and stable>=3 and worst>=-25 and avg>0)
        options.append(dict(cut=cut,fired=len(fired),worlds=len(groups),hit=hit,stable=int(stable),
                         worst=float(worst),mean=avg,valid=valid))
    supported=[r for r in options if r['valid']]
    best=max(supported,key=lambda r:(r['hit'],r['stable'],r['mean'])) if supported else None
    return best,options


def train():
    STORE.mkdir(exist_ok=True)
    refs=air_pairs.jobs()
    rows=[read(air_opportunities.STORE/f"{r['seed']}_{r['band']}/rewards.json") for r in refs]
    for r in rows:r['v']=features(r['x'],r['air_crew'])
    oof=[]
    for s in sorted({r['seed'] for r in rows}):
        lib=fit([r for r in rows if r['seed']!=s])
        oof.extend((r,*predict(lib,r['v'])) for r in rows if r['seed']==s)
    best,candidates=choose(oof)
    p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,cut=(best['cut'] if best else 2.),**fit(rows))
    atomic(p.with_suffix('.json'),dict(version=VERSION,sha256=digest(p),family='selective_sensing_value',
        incumbent=digest(PARENT),trials=len(air_opportunities.jobs()),cases=len(rows),worlds=len({r['seed'] for r in rows}),
        three_future_pairs=3*len(rows),enabled=bool(best),chosen=best,grouped_candidates=candidates,
        method='Offline counterfactual policy improvement. Estimate strict win probability, bounded gain and downside of rejecting vs accepting the same arrival. Wildfire-grouped fitting and threshold selection.',
        out_of_world=[dict(seed=r['seed'],band=r['band'],arrival=r['arrival'],gains=r['gains'],p=p,net=net) for r,p,net in oof]))
    print('Route option',best,'of',len(rows),'receipts in',len({r['seed'] for r in rows}),'wildfires',flush=True)


class Policy:
    def __init__(self,checkpoint):
        m=read(checkpoint.with_suffix('.json'))
        assert m['incumbent']==digest(PARENT)
        self.inc=precision_option.Policy(PARENT)
        self.used=False
        self.examined=False
        with np.load(checkpoint,allow_pickle=False) as data:
            self.cut=float(data['cut'])
            self.lib={k:data[k] for k in ('center','scale','beta','value')}

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.)
        adopt,info=self.inc(x[:len(geometry.NAMES)])
        if not adopt:
            self.used=True
            return False,dict(info,source='v9_mission')
        extra=x[air_contrast.START:]
        if not self.examined and air_opportunities.eligible(x,extra):
            self.examined=True
            p,v=predict(self.lib,features(x,extra))
            self.used=p>=self.cut and v>0
            info.update(source='sensing' if self.used else 'adopt',probability_accept=float(not self.used),
                        estimated_chance_of_benefit=p,estimated_net_benefit=v)
        return not self.used,info


if __name__=='__main__':
    train()
