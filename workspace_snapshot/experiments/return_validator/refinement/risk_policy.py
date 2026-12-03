"""Learn a shallow, abstaining veto policy from paired terminal returns.

A return is compared with nearby returns from DIFFERENT training worlds. The
split policy is fitted on one collection of worlds and checked on another.
Only public quantities and the trained reference bank are used at inference.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .runtime import ROOT,read,atomic,digest
from .value import Policy as Proposal,VERSION as FIRST
from .geometry import NAMES
from .risk_pairs import CALIB,NEW,RISK,VETO_FLOOR,jobs,raw_score

VERSION='calibrated_veto_v2'
NEAR_NAMES=['public_0','public_2','public_5','public_6','public_7','public_45','public_47',
            'commanded','crew_covered','contain','move','inherited_work','goal_shift','nearest_reported_fire',
            'travel_to_requested_goal','goal_to_current_fire','share_unstaffed_observed_fire',
            'fire_absent_now','fire_absent_at_request','share_interrupted','old_goal_to_fire','new_goal_to_fire',
            'share_diverted_from_known_fire','new_goals_spread','new_goal_x','new_goal_y']
NEAR=[NAMES.index(k) for k in NEAR_NAMES]
N_ALL=NAMES+['proposal_score','near_mean_gain','near_median_gain','near_harm_rate',
             'near_worst_loss','near_positive_rate','near_distance']


def nearest(x,bank,omit=None):
    query=np.clip((np.asarray(x)[NEAR]-bank['center'])/bank['scale'],-4,4)
    ds=((bank['vectors']-query)**2).mean(1)
    seeds=bank['seeds'];returns=bank['returns']
    order=np.argsort(ds,kind='stable')
    seen=set() if omit is None else {omit}
    use=[]
    for i in order:
        if seeds[i] in seen:continue
        seen.add(seeds[i]);use.append(i)
        if len(use)==7:break
    g=returns[use]
    return [g.mean()/50,np.median(g)/50,(g<0).mean(),np.maximum(-g,0).max()/50,
            (g>0).mean(),float(np.sqrt(ds[use[-1]]))]


def data(episodes,bank,discovery):
    index=[];xx=[];gain=[]
    for j,((s,b),series) in enumerate(episodes.items()):
        for r in series:
            xx.append([*r['x'],r['proposal_score']/40,*nearest(r['x'],bank,s if discovery else None)])
            index.append(j);gain.append(r['gain'])
    return dict(keys=list(episodes),x=np.array(xx),episode=np.asarray(index),gain=np.array(gain,float))


def stats(batch,mask):
    keys=batch['keys']
    first=np.full(len(keys),len(mask),dtype=int)
    hit=np.flatnonzero(mask)
    np.minimum.at(first,batch['episode'][hit],hit)
    selected=first<len(mask)
    gain=np.r_[batch['gain'],0.][first]
    by_seed=defaultdict(list)
    for (s,b),v in zip(keys,gain):by_seed[s].append(v)
    scene=np.array([np.mean(v) for v in by_seed.values()])
    benefit=float(scene.mean());down=float(np.maximum(-gain,0).mean())
    worst=float(np.maximum(-gain,0).max())
    helped={s for (s,b),v in zip(keys,gain) if v>0}
    harm=int((gain<0).sum());se=float(scene.std(ddof=1)/np.sqrt(len(scene)))
    return dict(n=len(keys),veto=int(selected.sum()),help=int((gain>0).sum()),help_seeds=len(helped),
                harm=harm,worst_loss=worst,mean_gain=benefit,score=benefit-1.0*se-2.0*down-.35*worst),tuple(first)


def thresholds(x):
    for i,col in enumerate(x.T):
        vals=np.unique(col)
        if len(vals)<2:continue
        th=[float(np.mean(vals))] if len(vals)==2 else sorted(set(np.quantile(col,[.15,.35,.50,.65,.85]).tolist()))
        for c in th:
            for above in (False,True):
                m=col>c if above else col<=c
                if m.sum()<4 or (~m).sum()<4:continue
                yield (i,c,above),m


def masks(batch,rules):
    result=np.ones(len(batch['gain']),bool)
    for i,c,above in rules:
        v=batch['x'][:,i]
        result &= (v>c if above else v<=c)
    return result


def fit(name=VERSION,extra_cal=()):
    # Pilot and confirmation outcomes are never present in the reference bank.
    files=sorted(RISK.glob('*/returns.json'))
    allsets={tuple(map(int,f.parent.name.split('_'))):read(f) for f in files}
    assert set(jobs())<=set(allsets)
    calibration=set(CALIB)|set(extra_cal)
    disc={k:v for k,v in allsets.items() if k[0] not in calibration}
    cal={k:v for k,v in allsets.items() if k[0] in calibration}
    cases=[r for v in disc.values() for r in v]
    raw=np.array([r['x'] for r in cases])[:,NEAR]
    center=raw.mean(0);scale=raw.std(0).clip(.14)
    bank=dict(center=center,scale=scale,vectors=np.clip((raw-center)/scale,-4,4),
              seeds=np.array([r['seed'] for r in cases]),returns=np.array([r['gain'] for r in cases],float))
    train=data(disc,bank,True);validation=data(cal,bank,False)
    splits=list(thresholds(train['x']))
    def evaluated(rules,mask):
        performance,signature=stats(train,mask)
        if performance['help_seeds']<3 or performance['veto']<5:return None
        return (performance['score'],rules,performance,signature)
    singles=[]
    for rule,m in splits:
        item=evaluated([rule],m)
        if item:singles.append(item)
    singles.sort(reverse=True,key=lambda z:z[0])
    leaders=[];used=set()
    for item in singles:
        i=item[1][0][0]
        if i in used:continue
        used.add(i);leaders.append(item)
        if len(leaders)>=18:break
    candidates=singles.copy()
    for _,rules,_,_ in leaders:
        first=masks(train,rules)
        for rule,m in splits:
            if rule[0]==rules[0][0]:continue
            item=evaluated(rules+[rule],first&m)
            if item:candidates.append(item)
    ordered=sorted(candidates,key=lambda z:(z[0],-len(z[1])),reverse=True)
    # Diversity is based on which intervention the rule makes in each trajectory.
    # Reserve separate places for safe training policies and broadly useful ones.
    shortlist=[];signatures=[]
    for item in ordered:
        sig=np.asarray(item[3])
        if any((sig!=other).sum()<max(3,len(sig)//15) for other in signatures):continue
        signatures.append(sig);shortlist.append(item)
        if len(shortlist)>=8:break
    assert shortlist
    results=[]
    for _,rules,discovery,_ in shortlist:
        val,_=stats(validation,masks(validation,rules))
        passed=val['harm']==0 and val['help_seeds']>=2 and val['mean_gain']>0
        results.append(dict(rules=rules,readable=[dict(feature=N_ALL[i],threshold=c,above=above) for i,c,above in rules],
                            discovery=discovery,calibration=val,calibration_passed=passed))
    winner=max(results,key=lambda z:(z['calibration_passed'],z['calibration']['score'],z['discovery']['score']))
    out=ROOT/'models'/f'{name}.npz'
    if out.exists():raise FileExistsError(out)
    np.savez_compressed(out,**bank,rules=np.array(winner['rules'],float))
    atomic(out.with_suffix('.json'),dict(version=name,sha256=digest(out),parent=digest(ROOT/'models'/f'{FIRST}.npz'),
          method='Offline constrained policy improvement; learned value proposer, empirical cross-world downside and shallow fitted stopping policy',
          proposal_floor=VETO_FLOOR,discovery_seeds=sorted({s for s,b in disc}),calibration_seeds=sorted(calibration),
          discovery_pairs=len(train['gain']),calibration_pairs=len(validation['gain']),selection=winner,
          alternatives=results,feature_names=N_ALL,calibration_passed=winner['calibration_passed']))


class Policy:
    def __init__(self,path):
        self.proposer=Proposal(ROOT/'models'/f'{FIRST}.npz')
        meta=read(path.with_suffix('.json'))
        assert meta['parent']==digest(ROOT/'models'/f'{FIRST}.npz')
        with np.load(path,allow_pickle=False) as z:
            self.bank={k:z[k] for k in ['center','scale','vectors','seeds','returns']}
            self.rules=[(int(i),float(c),bool(v)) for i,c,v in z['rules']]
        self.used=False

    def __call__(self,x):
        if self.used:return True,dict(probability_accept=1.,veto_budget_remaining=0)
        base=raw_score(self.proposer,x)
        if base<=VETO_FLOOR:return True,dict(probability_accept=1.,veto_budget_remaining=1,proposal_score=base)
        near=nearest(x,self.bank)
        state=np.r_[x,base/40,near]
        veto=all((state[i]>c if above else state[i]<=c) for i,c,above in self.rules)
        self.used=bool(veto)
        return not veto,dict(probability_accept=float(not veto),veto_budget_remaining=1,proposal_score=base,
                             neighbor_harm_rate=float(near[2]),neighbor_worst_loss=float(near[3]*50))


if __name__=='__main__':fit()
