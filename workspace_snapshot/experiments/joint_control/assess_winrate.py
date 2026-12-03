"""Strict seed-level assessment for the preregistered final comparison.

This tool does not run experiments, select seeds, or tune a candidate. It rejects
missing pairs, duplicate rows, changed protocols and mixed checkpoints.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

METHODS={'candidate','always_llm'}
PROTOCOL=['environment_version','planner_protocol_sha256','latency_config_sha256',
          'time_protocol_sha256']
METHOD_CONFIG=['checkpoint_sha256','controller_config_sha256']


def assess(rows, seeds, repeats=3):
    expected={(s,r,m) for s in seeds for r in range(repeats) for m in METHODS}
    bykey={};configurations={m:set() for m in METHODS}
    protocol=set()
    for raw in rows:
        x=dict(raw);s=int(x['seed']);r=int(x['repeat']);m=x['method'];key=(s,r,m)
        if key not in expected:raise ValueError(f'Unregistered row: {key}')
        if key in bykey:raise ValueError(f'Duplicate row: {key}')
        if int(x['t'])!=600:raise ValueError(f'Incomplete horizon: {key}')
        value=float(x['burned_cells'])
        if not np.isfinite(value) or value<0 or not value.is_integer():
            raise ValueError(f'Invalid final cell count: {key}')
        if not all(x.get(k) for k in PROTOCOL+METHOD_CONFIG+['run_seed']):
            raise ValueError(f'Missing provenance: {key}')
        x['burned_cells']=value
        protocol.add(tuple(x[k] for k in PROTOCOL))
        configurations[m].add(tuple(x[k] for k in METHOD_CONFIG))
        bykey[key]=x
    missing=expected-bykey.keys()
    if missing:raise ValueError(f'Missing {len(missing)} registered rows; no partial win-rate report')
    if len(protocol)!=1:raise ValueError('Environment, latency, planner or timing protocol changed')
    if any(len(v)!=1 for v in configurations.values()):
        raise ValueError('Mixed checkpoints or deployment configurations within a method')
    per_seed=[]
    for s in seeds:
        differences=[];a=[];b=[];streams=[]
        for r in range(repeats):
            x=bykey[(s,r,'candidate')];y=bykey[(s,r,'always_llm')]
            if x['run_seed']!=y['run_seed']:raise ValueError(f'Unpaired random-stream seed: {s}/{r}')
            streams.append(x['run_seed']);a.append(x['burned_cells']);b.append(y['burned_cells'])
            differences.append(a[-1]-b[-1])
        if len(set(streams))!=repeats:raise ValueError(f'Repeated identical run seeds for scene {s}')
        delta=float(np.mean(differences))
        per_seed.append(dict(seed=s,candidate_mean=float(np.mean(a)),baseline_mean=float(np.mean(b)),
                             difference=delta,win=delta<0,tie=delta==0))
    wins=sum(r['win'] for r in per_seed);n=len(seeds)
    test=binomtest(wins,n,p=.8,alternative='greater')
    lower=float(test.proportion_ci(.95,method='exact').low)
    differences=[r['difference'] for r in per_seed]
    return dict(scene_count=n,runs_per_scene=repeats,total_episodes=len(rows),wins=wins,
                ties=sum(r['tie'] for r in per_seed),win_rate=wins/n,
                observed_win_rate_exceeds_80=wins/n>.8,
                one_sided_95_exact_lower=lower,confirmed_lower_exceeds_80=lower>.8,
                pvalue_vs_80=float(test.pvalue),mean_fire_difference=float(np.mean(differences)),
                median_fire_difference=float(np.median(differences)),worst_fire_difference=max(differences),
                per_seed=per_seed,
                interpretation='Seed-level wins under the fixed three-run protocol; rollouts are not independent scene samples.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--out',required=True)
    p.add_argument('--manifest',default='output/robust_gate_program_20261117/preregister.json')
    a=p.parse_args();manifest=json.loads(Path(a.manifest).read_text())
    with Path(a.csv).open() as f:rows=list(csv.DictReader(f))
    result=assess(rows,manifest['sealed_test_seeds'],manifest['test_runs_per_seed'])
    out=Path(a.out);assert not out.exists(),'Preserve earlier final-test reports'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='per_seed'},ensure_ascii=False))


if __name__=='__main__':main()
