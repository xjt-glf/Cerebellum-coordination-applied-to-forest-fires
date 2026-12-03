"""Conservative policy improvement with counterfactual terminal rewards and a single optional veto."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit
from .runtime import ROOT,read,atomic,digest
from .features import NAMES
from .collect import cases

VERSION='single_veto_mc_v1'
SIZE=24


def representation(x,center,scale):
    z=np.clip((x-center)/scale,-3.5,3.5)
    # Nonlinear basis for time, actual latency and public fire status interacting
    # with crew and flight orders. Its random projection is fixed before training.
    w=np.random.default_rng(2741).normal(size=(len(center),24))/np.sqrt(len(center))
    return np.column_stack([np.ones(len(z)),z,np.tanh(z@w)])


def fit(rows,rng_seed):
    x=np.array([r['x'] for r in rows],float)
    gain=np.array([r['gain'] for r in rows],float)
    seeds=np.array([r['seed'] for r in rows]);unique=np.unique(seeds)
    episodes=[(r['seed'],r['band']) for r in rows]
    from collections import Counter
    counts=Counter(episodes)
    profile_worlds=Counter(b for s,b in counts)
    sampling_weight=np.array([1/(counts[s,b]*profile_worlds[b]) for s,b in episodes])
    center=x.mean(axis=0);scale=np.maximum(.14,x.std(axis=0))
    phi=representation(x,center,scale)
    penalty=np.diag(np.r_[.02,np.full(phi.shape[1]-1,16.)])
    target=np.column_stack([gain,np.maximum(0,-gain)])
    rng=np.random.default_rng(rng_seed)
    weights=[]
    for _ in range(SIZE):
        sample=rng.choice(unique,len(unique),replace=True)
        freq={s:sum(s==sample) for s in unique}
        # Match the six deployment profiles. A talkative low-latency episode
        # must not count fourteen times as much as a high-latency episode.
        w=np.array([freq[s] for s in seeds])*sampling_weight
        w*=len(w)/max(w.sum(),1.e-10)
        lhs=phi.T@(w[:,None]*phi)+penalty
        rhs=phi.T@(w[:,None]*target)
        weights.append(np.linalg.solve(lhs,rhs))
    return dict(center=center,scale=scale,weights=np.stack(weights))


def predict(bundle,x):
    phi=representation(np.atleast_2d(x),bundle['center'],bundle['scale'])
    v=np.einsum('nf,hfo->nho',phi,bundle['weights'])
    return np.column_stack([v[:,:,0].mean(1),v[:,:,0].std(1),np.maximum(v[:,:,1],0).mean(1)])


def simulate_one_veto(series,pars):
    beta,loss_cost,margin=pars
    for r in series:
        v,unc,down=r['prediction']
        if v-beta*unc-loss_cost*down>margin:return r
    return None


def train(name=VERSION):
    folders=sorted((ROOT/'training').glob('*/returns.json'))
    combined=[read(f) for f in folders]
    episodes={(int(f.parent.name.split('_')[0]),int(f.parent.name.split('_')[1])):items for f,items in zip(folders,combined)}
    assert set(cases()).issubset(episodes)
    rows=[r for series in combined for r in series]
    seeds=np.array(sorted({s for s,b in episodes}));folds=np.array_split(np.random.default_rng(842).permutation(seeds),5)
    # Predictions for selecting the reject margin never train on the held-out wildfire world.
    for i,group in enumerate(folds):
        trainrows=[r for r in rows if r['seed'] not in group]
        test=[r for r in rows if r['seed'] in group]
        bundle=fit(trainrows,9840+i)
        for r,p in zip(test,predict(bundle,[r['x'] for r in test])):r['prediction']=p.tolist()
    trials=[]
    for beta in (.5,1.,1.5):
        for cost in (.25,.75):
            for margin in (0.,6.,15.,30.):
                gains=defaultdict(list);by_profile=defaultdict(list);chosen=[]
                for (s,b),series in episodes.items():
                    selected=simulate_one_veto(series,(beta,cost,margin))
                    g=0 if selected is None else selected['gain']
                    gains[s].append(g)
                    by_profile[b].append(g)
                    if selected is not None:chosen.append((s,b,g))
                avg=np.array([np.mean(v) for v in gains.values()])
                mean=float(avg.mean());down=float(np.maximum(-avg,0).mean())
                se=float(avg.std(ddof=1)/np.sqrt(len(avg)))
                active=len({s for s,b,g in chosen})
                worst_profile=float(min(np.mean(v) for v in by_profile.values()))
                key=mean-down-.8*se+.25*min(0.,worst_profile)
                trials.append(dict(beta=beta,downside=cost,margin=margin,score=key,
                    mean_gain=mean,mean_downside=down,scene_se=se,worst_profile_mean=worst_profile,
                    active_seeds=active,vetoed_episodes=len(chosen),
                    vetoes_helped=sum(g>0 for _,_,g in chosen),vetoes_hurt=sum(g<0 for _,_,g in chosen),
                    eligible=active>=max(3,len(seeds)//5)))
    eligible=[v for v in trials if v['eligible']]
    if not eligible:eligible=trials
    best=max(eligible,key=lambda z:(z['score'],z['mean_gain'],-z['vetoes_hurt'],z['margin']))
    bundle=fit(rows,12782)
    out=ROOT/'models'/f'{name}.npz'
    if out.exists():raise FileExistsError(out)
    np.savez_compressed(out,**bundle,parameters=np.array([best['beta'],best['downside'],best['margin']]))
    atomic(ROOT/'models'/f'{name}.json',dict(method='offline Monte Carlo action-value policy improvement; one optional veto, fitted signed benefit and downside on actual paired terminal fire outcomes',
        version=name,sha256=digest(out),feature_names=NAMES,grouped_training_seeds=seeds.tolist(),
        n_training_episodes=len(combined),n_terminal_pairs=len(rows),selected=best,grouped_oof_candidates=trials,
        meaning='positive gain = accepting every command burned more than vetoing only this one'))
    return out


class Policy:
    def __init__(self,path):
        z=np.load(path,allow_pickle=False)
        self.bundle={k:z[k] for k in ('center','scale','weights')}
        self.beta,self.loss_cost,self.margin=z['parameters']
        self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        gain,unc,down=predict(self.bundle,x)[0]
        score=gain-self.beta*unc-self.loss_cost*down-self.margin
        accept=score<=0
        if not accept:self.used=True
        return bool(accept),dict(probability_accept=float(expit(-score/16)),predicted_gain=float(gain),
            ensemble_std=float(unc),predicted_downside=float(down),veto_score=float(score),veto_budget_remaining=1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default=VERSION);a=p.parse_args();train(a.name)
