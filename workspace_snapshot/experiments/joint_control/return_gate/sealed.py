"""Freeze a single candidate, run its registered natural-latency cohort, audit and score."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from .core import ROOT
from .screen import STORE, batch
from .report import audit
from ..assess_winrate import assess
from ..fire_gate.protocol import read, atomic, digest, REPO
from ...mac_gate.runtime import RUNTIME

REGISTRY=REPO/'output/robust_gate_program_20261117/preregister.json'
FOLDER=STORE/'sealed'


def fingerprint(files):
    pairs=[(str(p.relative_to(REPO)),digest(p)) for p in sorted(files)]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def signatures():
    path=Path(__file__).resolve().parent
    return dict(environment_version=fingerprint([RUNTIME/'manifest.json',path.parent/'gate20.py',
             path.parent/'train.py',path.parent/'three_action.py',path.parent/'execution.py',
             path.parent/'revision.py',path.parent.parent/'mac_gate/runtime.py']),
        planner_protocol_sha256=fingerprint([ROOT/'PLANNER.md',path/'sol_inbox.py',path/'inbox.py',path.parent/'fire_gate/planner.py']),
        latency_config_sha256=digest(path.parent.parent/'mac_gate/latency.py'),
        time_protocol_sha256=fingerprint([path/'core.py',path/'screen.py',path.parent/'fire_gate/episode.py']),
        model_code_sha256=fingerprint([path/q for q in ['fit.py','geometry.py','relative.py','crew.py','crew_value.py','opening.py','fleet.py']]),
        registry_sha256=digest(REGISTRY))


def freeze(name):
    FOLDER.mkdir(exist_ok=True)
    path=FOLDER/'candidate.json'
    if path.exists():raise ValueError('A primary candidate has already been frozen')
    spec=read(REGISTRY)
    assert STORE.name=='sol'
    for seed in spec['sealed_test_seeds']:
        assert not any((STORE/'runs').glob(f'{seed}_*')), 'A registered test scene was previously opened'
    atomic(path,dict(candidate=name,checkpoint_sha256=digest(ROOT/'models'/f'{name}.pt'),**signatures()))


def qualified(name):
    prospective=read(STORE/'development'/f'{name}_prospective.json')
    assert prospective['sha256']==digest(ROOT/'models'/f'{name}.pt')
    panels=[list(range(19241001,19241009)),prospective['seeds']]
    counts=[]
    for seeds in panels:
        differences=[];best=[];coverage=[]
        for s in seeds:
            info={a:audit(STORE/'runs'/f'{s}_-1_0_{a}') for a in [name,'always','rl','h3']}
            assert len({r['initial'] for r in info.values()})==1
            assert info[name]['policy_hash']==prospective['sha256']
            differences.append(info[name]['burn']-info['always']['burn'])
            best.append(info[name]['burn']<min(info[a]['burn'] for a in ['rl','h3','always']))
            coverage.append(info[name]['coverage']-info['always']['coverage'])
        counts.append(dict(seeds=seeds,wins=sum(v<0 for v in differences),mean_delta=mean(differences),
                           strict_best=sum(best),mean_coverage_delta=mean(coverage)))
    ok=all(v['wins']>=prospective['strict_primary_wins_for_advance'] and v['mean_delta']<0 for v in counts)
    atomic(STORE/'development'/f'{name}_promotion.json',dict(eligible=ok,panels=counts))
    return ok


def verify():
    d=read(FOLDER/'candidate.json')
    assert STORE.name=='sol' and all(d[k]==v for k,v in signatures().items())
    assert digest(ROOT/'models'/f"{d['candidate']}.pt")==d['checkpoint_sha256']
    return d


def run(workers):
    d=verify();spec=read(REGISTRY)
    jobs=[(s,-1,r,a) for s in spec['sealed_test_seeds'] for r in range(spec['test_runs_per_seed'])
          for a in ('rl','h3','always',d['candidate'])]
    batch(jobs,workers)
    verify()


def score():
    d=verify();spec=read(REGISTRY);seeds=spec['sealed_test_seeds'];n=spec['test_runs_per_seed']
    arms=['always','rl','h3',d['candidate']];pairs=[];results=[]
    for s in seeds:
        numbers={a:[] for a in arms}
        for r in range(n):
            info={a:audit(STORE/'runs'/f'{s}_-1_{r}_{a}') for a in arms}
            assert len({v['initial'] for v in info.values()})==1
            for a in arms:numbers[a].append(info[a]['burn'])
            for a,m in [('always','always_llm'),(d['candidate'],'candidate')]:
                assert a=='always' or info[a]['policy_hash']==d['checkpoint_sha256']
                pairs.append(dict(seed=s,repeat=r,method=m,t=600,burned_cells=info[a]['burn'],
                    checkpoint_sha256=info[a]['policy_hash'],controller_config_sha256=d['model_code_sha256'],
                    run_seed=s+70000+r*1_000_003,**{k:d[k] for k in ['environment_version',
                    'planner_protocol_sha256','latency_config_sha256','time_protocol_sha256']}))
        avg={a:mean(v) for a,v in numbers.items()}
        results.append(dict(seed=s,**avg,strict_best=avg[arms[-1]]<min(avg[a] for a in arms[:-1])))
    primary=assess(pairs,seeds,n)
    primary['strict_best_among_four']=sum(r['strict_best'] for r in results)
    atomic(FOLDER/'primary.json',primary)
    for filename,rows in [('pairs.csv',pairs),('four_arms.csv',results)]:
        with (FOLDER/filename).open('w') as dest:
            writer=csv.DictWriter(dest,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['qualify','freeze','run','score'])
    ap.add_argument('candidate',nargs='?');ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    if args.mode=='qualify':
        if not qualified(args.candidate):raise SystemExit(2)
    elif args.mode=='freeze':freeze(args.candidate)
    elif args.mode=='run':run(args.workers)
    else:score()
