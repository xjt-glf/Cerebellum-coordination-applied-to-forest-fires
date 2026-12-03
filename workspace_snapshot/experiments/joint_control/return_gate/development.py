"""Summarize terminal and trajectory comparisons on development scenes only."""
import argparse
from collections import defaultdict
import csv
from statistics import mean
from .screen import STORE, DEV
from ..fire_gate.protocol import read,atomic


def summarize(name,seeds):
    rows=[];grouped=defaultdict(list)
    for s in seeds:
        for b in [-1,0,1,2,3,4]:
            paths={a:STORE/'runs'/f'{s}_{b}_0_{a}' for a in ['rl','h3','always',name]}
            if not all((d/'result.json').exists() for d in paths.values()):continue
            m={a:read(d/'result.json') for a,d in paths.items()}
            assert len({r['initial'] for r in m.values()})==1
            burn={a:r['burn'] for a,r in m.items()}
            primary=burn[name]-burn['always']
            gaps=[q['sample']['delay'] for q in read(paths[name]/'requests.json')]
            ref_gaps=[q['sample']['delay'] for q in read(paths['always']/'requests.json')]
            decisions=read(paths[name]/'decisions.json')
            row=dict(seed=s,band=b,**burn,delta_always=primary,strict_best=burn[name]<min(burn[a] for a in ['rl','h3','always']),
                requests=m[name]['requests'],reference_requests=m['always']['requests'],
                L=sum(r['action']==0 for r in decisions),QR=sum(r['action']==2 for r in decisions),QH=sum(r['action']==1 for r in decisions),
                mean_actual_delay=mean(gaps) if gaps else None,reference_actual_delay=mean(ref_gaps) if ref_gaps else None,
                coverage=m[name]['coverage'],reference_coverage=m['always']['coverage'],
                exploration=m[name]['exploration'],reference_exploration=m['always']['exploration'],
                fusion=(m[name]['coverage']+m[name]['exploration'])/2)
            rows.append(row);grouped[b].append(row)
    dest=STORE/'development';dest.mkdir(exist_ok=True)
    period='main' if tuple(seeds)==tuple(DEV) else 'confirmation'
    if rows:
        with (dest/f'{name}_{period}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    bands={b:dict(paired_scenes=len(v),wins=sum(r['delta_always']<0 for r in v),
              ties=sum(r['delta_always']==0 for r in v),strict_best=sum(r['strict_best'] for r in v),
              mean_delta=mean(r['delta_always'] for r in v),mean_coverage_delta=mean(r['coverage']-r['reference_coverage'] for r in v))
             for b,v in grouped.items()}
    atomic(dest/f'{name}_{period}.json',dict(candidate=name,registered_scenes=list(seeds),by_band=bands))
    return bands


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+');ap.add_argument('--confirmation',action='store_true')
    o=ap.parse_args()
    for name in o.names:
        seeds=read(STORE/'development'/f'{name}_prospective.json')['seeds'] if o.confirmation else DEV
        print(name,summarize(name,seeds))
