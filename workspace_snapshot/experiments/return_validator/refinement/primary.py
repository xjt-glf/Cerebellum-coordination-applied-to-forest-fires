"""User-specified 95% paired non-worsening and strict mean-burn improvement."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import argparse

from . import small,first_arrival,arrival_shift,regime,features,geometry,value,runtime,risk_pairs,summary
from .runtime import ROOT,read,atomic,digest
from .. import common,engine

V=first_arrival.VERSION
OUT=ROOT/'nonworse95'
MANIFEST=OUT/'frozen.json'
PROFILES=small.PROFILES


def measure(deltas):
    vals=list(deltas)
    if not vals:raise ValueError('empty paired panel')
    wins=sum(x<0 for x in vals);losses=sum(x>0 for x in vals);ties=len(vals)-wins-losses
    avg=mean(vals)
    return dict(pairs=len(vals),wins=wins,ties=ties,losses=losses,nonworse=wins+ties,
                strict_win_rate=wins/len(vals),nonworse_rate=(wins+ties)/len(vals),mean_delta=avg,
                passed=100*(wins+ties)>=95*len(vals) and avg<0)


def evaluate_summary(info):
    key={(d['seed'],d['band']) for d in info['details']}
    assert len(key)==len(info['details']) and all({b for ss,b in key if ss==s}==set(PROFILES) for s,b in key)
    return measure(d['delta'] for d in info['details'])


def register():
    OUT.mkdir(exist_ok=True)
    files=[ROOT/'models'/n for n in (f'{V}.npz',f'{arrival_shift.VERSION}.npz',f'{regime.VERSION}.npz',f'{value.VERSION}.npz')]
    sources=[Path(m.__file__) for m in (first_arrival,arrival_shift,regime,value,features,geometry,risk_pairs,engine,runtime)]
    repo=ROOT.parents[1]
    signature={str(f.relative_to(repo)):digest(f) for f in files+sources}
    known={}
    for name in ('pilot','v6_regression','independent_v7'):
        z=read(ROOT/name/f'{V}.json');assert z['sha256']==digest(files[0])
        known[name]=evaluate_summary(z)
    assert all(q['passed'] for q in known.values())
    doc=dict(candidate=V,checkpoint=digest(files[0]),gate=common.GATE_SHA,dependencies=signature,profiles=list(PROFILES),
        metric='For every wildfire seed and latency setting first average paired terminal-burn differences over common communication streams. Count zero as a tie. Pass iff at least 95% of pairs have delta <=0 AND overall equal-pair mean delta <0. Report strict wins, ties and losses separately.',
        rule_timing='User revised threshold after v7 eight-world calibration and before opening the four two-stream confirmation worlds or evaluating v7 on the historical 50 seeds.',
        known_panels=known,confirmation_worlds=list(small.PANELS['confirmation'][0]),confirmation_repeats=[0,1],
        formal_worlds=list(common.SEEDS),formal_repeats=[0,1,2],formal_min_nonworse=285,formal_pairs=300,
        formal_worlds_previously_used='Original natural-delay results and a partial older verifier fixed-profile evaluation were inspected. The published 50-world benchmark is a fixed re-evaluation panel.',
        decision_scope='At most one veto per episode. Default adoption follows the same deterministic frozen PPO and signed planner.')
    if MANIFEST.exists():assert doc==read(MANIFEST)
    else:atomic(MANIFEST,doc)
    return doc


def confirm(workers):
    doc=register()
    seeds,reps=small.PANELS['confirmation']
    jobs=[('confirmation',s,b,r,arm) for s in seeds for b in PROFILES for r in reps for arm in ('accept',V)]
    with ProcessPoolExecutor(workers) as pool:list(pool.map(small.rollout,jobs))
    info=small.score('confirmation',V)
    result=evaluate_summary(info)
    result.update(checkpoint=doc['checkpoint'],paired_file_sha256=digest(ROOT/'confirmation'/f'{V}.json'))
    atomic(OUT/'confirmation.json',result)
    summary.render()
    print(result,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['freeze','confirm']);ap.add_argument('--workers',type=int,default=7)
    args=ap.parse_args()
    if args.mode=='freeze':register()
    else:confirm(args.workers)
