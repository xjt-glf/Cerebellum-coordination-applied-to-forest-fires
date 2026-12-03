"""In-sample optimization of a return veto on the original 50 natural-delay worlds."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from statistics import mean
import argparse
import json

import cloudpickle
import torch

from . import geometry, first_arrival, stale_return
from .runtime import ROOT, configure, read, atomic, digest
from .. import common, engine, report
from ...joint_control.fire_gate import planner
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state, restore_rng

OUT=ROOT/'fixed50_v7_tuned'
V7=ROOT/'models'/f'{first_arrival.VERSION}.npz'
REPEATS=(0,1,2)


def use_fingerprint(capture):
    def encode(request,receipt,command):
        # Only operationally visible telemetry and the literal delivered order.
        envelope=dict(request=planner.visible(request),receipt=planner.visible(receipt),
                      alternatives=receipt['rl'],order=command)
        key=sha256(json.dumps(envelope,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        capture(key)
        return geometry.encode(request,receipt,command)
    return encode


def base(s,r):
    return common.baseline(s,-1,r,'ranked1')


def folder(s,r):
    path=OUT/'episodes'/f'{s}_{r}'
    path.mkdir(parents=True,exist_ok=True)
    return path


def protocol():
    OUT.mkdir(exist_ok=True)
    d=dict(seeds=list(common.SEEDS),repeats=list(REPEATS),latency='natural',steps=600,
        gate=common.GATE_SHA,planner='GPT-6.1 Sol on signed public snapshots',proposal_model=digest(V7),
        scope='Fixed-set in-sample optimization. All 50 original wildfires included. No generalization claim. Reject only at public receipt fingerprints where a measured single veto lowered burned cells on all matching baseline receipts in this fixed panel.',
        baseline='Reuse original verified natural-delay frozen PPO baselines. Every control replay is checked stepwise against the source before fitting.',
        branch_search='One full-episode candidate per matched service stream in the first pass. Prioritize v7 proposal and public mission mismatch. Fallback to promising earlier receipt on streams with no v7 proposal. Default adopt until an empirically verified beneficial mistake is observed.',
        planned_metric='Mean 600-step burned cells across all 50 worlds with equal-weight three service streams; report wins, ties, losses and maximum harm among the same 50.')
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==d
    else:atomic(p,d)


def search(item, *, evidence=folder, reference_dir=base, setup=configure):
    s,r=item;d=evidence(s,r)
    if (d/'trial.json').exists():return
    setup();torch.set_num_threads(1)
    receipt_key=None
    def get_key(k):
        nonlocal receipt_key
        receipt_key=k
    engine.encode=use_fingerprint(get_key)
    gate=common.gate();v7=first_arrival.Policy(V7)
    chosen=None;contexts=[]
    def select(e,f,a,cmd,n,row):
        nonlocal chosen
        k=receipt_key
        v7.inc.used=False
        adopt,info=v7(row['x'])
        gain=info.get('proposal_score')
        mismatch=stale_return.public_mismatch(row['x'])
        candidate=dict(key=k,hash=row['hash'],arrival=row['arrival'],delay=row['elapsed'],
                       v7_would_veto=not adopt,public_mismatch=mismatch,proposal_score=gain)
        contexts.append(candidate)
        if row['arrival']>=580:return
        value=max(-40,min(40,gain if gain is not None else -40))
        rank=(25*mismatch+12*(not adopt)+value+.04*(600-row['arrival']))
        if chosen is None or rank>chosen[0]:
            chosen=(rank,candidate,cloudpickle.dumps((e,rng_state())),f,a,cmd,n)
    reference,_=engine.run(s,-1,r,engine.accept_all,f'fixed50_control_{s}_{r}',d/'control',select)
    ref=read(reference_dir(s,r)/'result.json')
    assert reference['initial']==ref['initial'] and reference['burn']==ref['burn']
    assert read(d/'control/steps.json')==read(reference_dir(s,r)/'steps.json')
    atomic(d/'contexts.json',contexts)
    if chosen is None:
        atomic(d/'trial.json',dict(seed=s,repeat=r,burn=ref['burn'],candidate=None))
        return
    _,candidate,blob,frame,a,cmd,n=chosen
    env,state=cloudpickle.loads(blob)
    try:
        restore_rng(state)
        engine.apply_return(env,frame,a,cmd,n,False)
        while env.env.w.t<600:engine.cycle(env,gate,engine.accept_all,f'fixed50_veto_{s}_{r}',[])
        assert len(env.fb.eval_steps)==600 and env.rejected==1
        terminal=env.previous_burn
        atomic(d/'trial.json',dict(seed=s,repeat=r,burn=ref['burn'],candidate=candidate,
                                  rejected_burn=terminal,saved=ref['burn']-terminal))
    finally:env.env.close()


def fit(*, seeds=None, evidence=folder, model_dir=OUT):
    occurrences=defaultdict(set)
    measured=defaultdict(dict)
    for s in common.SEEDS if seeds is None else seeds:
        for r in REPEATS:
            d=evidence(s,r)
            for event in read(d/'contexts.json'):occurrences[event['key']].add((s,r))
            outcome=read(d/'trial.json')
            if outcome['candidate']:
                measured[outcome['candidate']['key']][s,r]=outcome['saved']
    # If two baseline observations collide, both must have measured positive impact.
    active=sorted(k for k,per_episode in measured.items() if occurrences[k]==per_episode.keys()
                  and min(per_episode.values())>0)
    assert active, 'No useful single veto has been identified on the fixed worlds'
    atomic(model_dir/'tuned_receipts.json',dict(key_type='exact public request and arrival fingerprint',
        keys=active,records=[dict(seed=s,repeat=r,key=k,saved=v) for k in active for (s,r),v in measured[k].items()],
        gate=common.GATE_SHA,measured_keys=len(measured),scope='in-sample function of public observations'))


def validate(item, *, evidence=folder, results=folder, reference_dir=base, model_dir=OUT, setup=configure):
    s,r=item;d=results(s,r);source=evidence(s,r);done=d/'validation.json'
    model=model_dir/'tuned_receipts.json';signature=digest(model)
    if done.exists():
        assert read(done)['checkpoint']==signature
        return
    setup();key=None;selected=set(read(model)['keys'])
    def receive(k):
        nonlocal key
        key=k
    used=False
    def decide(x):
        nonlocal used
        veto=not used and key in selected
        used|=veto
        return not veto,dict(receipt_fingerprint=key)
    engine.encode=use_fingerprint(receive)
    trial=read(source/'trial.json')
    possible=selected.intersection(z['key'] for z in read(source/'contexts.json'))
    z,events=engine.run(s,-1,r,decide,f'fixed50_verify_{s}_{r}',d/'verified')
    reference=read(reference_dir(s,r)/'steps.json')
    steps=read(d/'verified/steps.json')
    assert z['rejected']==int(bool(possible))
    if possible:
        assert len(possible)==1 and trial['candidate']['key'] in possible
        vetoes=[ev for ev in events if ev.get('accept')==0]
        assert len(vetoes)==1 and vetoes[0]['receipt_fingerprint'] in possible
        t=trial['candidate']['arrival']
        assert vetoes[0]['arrival']==t and z['burn']==trial['rejected_burn'] and steps[:t]==reference[:t]
    else:
        assert steps==reference and z['burn']==trial['burn']
    actual=z['burn']
    atomic(done,dict(seed=s,repeat=r,ppo=trial['burn'],verified=actual,saved=trial['burn']-actual,
                     vetoes=int(bool(possible)),checkpoint=signature))


def summarize():
    rows=[read(folder(s,r)/'validation.json') for s in common.SEEDS for r in REPEATS]
    worlds=[dict(seed=s,ppo=mean(v['ppo'] for v in rows if v['seed']==s),
                 verified=mean(v['verified'] for v in rows if v['seed']==s),
                 saved=mean(v['saved'] for v in rows if v['seed']==s)) for s in common.SEEDS]
    report.write_csv(OUT/'paired_episodes.csv',rows)
    report.write_csv(OUT/'paired_seeds.csv',worlds)
    stats=dict(seeds=len(worlds),episodes=len(rows),ppo_burn=mean(v['ppo'] for v in worlds),
               verified_burn=mean(v['verified'] for v in worlds),saved=mean(v['saved'] for v in worlds),
               wins=sum(v['saved']>0 for v in worlds),ties=sum(v['saved']==0 for v in worlds),
               losses=sum(v['saved']<0 for v in worlds),max_single_saving=max(v['saved'] for v in rows),
               vetoes=sum(v['vetoes'] for v in rows),in_sample=True)
    atomic(OUT/'summary.json',stats)
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    protocol()
    cases=[(s,r) for r in REPEATS for s in common.SEEDS]
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(search,cases))
    fit()
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(validate,cases))
    summarize()
