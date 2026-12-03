"""Compare consequential staleness with both pure PPO and v7 on identical worlds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import os
from statistics import mean, median

from . import staleness, critical_validity, stale_return, first_arrival, geometry, primary, small

policy={"v12":staleness,"v14":critical_validity,"v15":stale_return}[os.environ.get("RETURN_STALENESS_VERSION","v12")]
from .runtime import ROOT, configure, read, atomic, digest
from .. import common, engine, report

ARMS=('accept',first_arrival.VERSION,policy.VERSION)
REGRESSION=(('confirmation',range(18427201,18427205),(0,1)),
            ('independent_v7',range(18327601,18327609),(0,)))


def run(job):
    panel,s,b,r,arm=job
    d=ROOT/panel/f'{s}_{b}_{r}_{arm}'
    if (d/'validated.json').exists():
        return
    if arm!=policy.VERSION:
        return small.rollout(job)
    configure();engine.encode=geometry.encode
    engine.run(s,b,r,policy.Policy(),f'staleness_{panel}_{s}_{b}_{r}',d)
    atomic(d/'validated.json',dict(sha256=digest(policy.CHECKPOINT),steps=digest(d/'steps.json'),result=digest(d/'result.json')))


def episodes(panel,seeds,reps):
    for seed in seeds:
        for band in small.PROFILES:
            for rep in reps:
                folders=[ROOT/panel/f'{seed}_{band}_{rep}_{arm}' for arm in ARMS]
                runs=[]
                for d in folders:
                    v=read(d/'validated.json')
                    assert v['result']==digest(d/'result.json') and v['steps']==digest(d/'steps.json')
                    runs.append(read(d/'result.json'))
                assert len({r['initial'] for r in runs})==1
                assert all(r['gate_sha256']==common.GATE_SHA for r in runs)
                if runs[2]['rejected']==0:
                    assert digest(folders[0]/'steps.json')==digest(folders[2]/'steps.json')
                a,v,n=runs
                yield dict(seed=seed,band=band,repeat=rep,burn=a['burn'],v7_burn=v['burn'],new_burn=n['burn'],
                           v7_rejected=v['rejected'],new_rejected=n['rejected'],new_delivered=n['adopted']+n['rejected'])


def measure(panel,seeds,reps):
    rows=list(episodes(panel,seeds,reps))
    pairs=[]
    for seed in seeds:
        for band in small.PROFILES:
            rs=[r for r in rows if r['seed']==seed and r['band']==band]
            pairs.append(dict(seed=seed,band=band,
                v7_delta=mean(r['v7_burn']-r['burn'] for r in rs),
                new_delta=mean(r['new_burn']-r['burn'] for r in rs)))
    res={}
    for arm in ('v7','new'):
        affected=[r['burn']-r[arm+'_burn'] for r in rows if r[arm+'_rejected']>0]
        w=[v for v in affected if v>0]
        res[arm]=dict(primary=primary.measure(z[arm+'_delta'] for z in pairs),
                      vetoes=sum(r[arm+'_rejected'] for r in rows),acted_episodes=len(affected),
                      acted_wins=len(w),acted_ties=affected.count(0),acted_losses=sum(i<0 for i in affected),
                      mean_save_when_win=mean(w) if w else None,median_save_when_win=median(w) if w else None,
                      max_save=max([0,*affected]),max_harm=-min([0,*affected]))
    res.update(direct=primary.measure(r['new_delta']-r['v7_delta'] for r in pairs),
               profiles=[dict(band=b,**{arm:primary.measure(z[arm+'_delta'] for z in pairs if z['band']==b)
                             for arm in ('v7','new')}) for b in small.PROFILES])
    report.write_csv(policy.OUT/f'{panel}_episodes.csv',rows)
    report.write_csv(policy.OUT/f'{panel}_seed_pairs.csv',pairs)
    atomic(policy.OUT/f'{panel}_report.json',res)
    print(panel,res,flush=True)


def main(mode):
    if mode=='regression':
        for panel,ss,reps in REGRESSION:
            pool_jobs=[(panel,s,b,r,policy.VERSION) for s in ss for b in small.PROFILES for r in reps]
            with ProcessPoolExecutor(7) as pool:list(pool.map(run,pool_jobs))
            measure(panel,ss,reps)
    else:
        panel=f'{policy.VERSION}_fresh'
        pool_jobs=[(panel,s,b,r,arm) for s in policy.TEST for b in small.PROFILES for r in (0,1) for arm in ARMS]
        with ProcessPoolExecutor(9) as pool:list(pool.map(run,pool_jobs))
        measure(panel,policy.TEST,(0,1))


if __name__=='__main__':main(sys.argv[1])
