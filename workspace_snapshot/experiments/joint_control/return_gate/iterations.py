"""Comparable development ledger for all trained candidates with complete eight-scene panels."""
import csv
from statistics import mean
from .screen import STORE,DEV
from .core import ROOT
from ..fire_gate.protocol import read,digest

NAMES=['sol_ppo1','ranked1','ranked2','factored1','crew1','relative1','credit1','fleet1','opening1','high1','constrained1']


def write():
    ledger=[]
    for a in NAMES:
        ck=ROOT/'models'/f'{a}.pt'
        if not ck.is_file():continue
        sha=digest(ck)
        for b in [-1,0,1,2,3,4]:
            records=[]
            for s in DEV:
                paths=[STORE/'runs'/f'{s}_{b}_0_{v}'/'result.json' for v in [a,'always','rl','h3']]
                if not all(p.is_file() for p in paths):break
                c,r,l,h=[read(p) for p in paths]
                assert len({m['initial'] for m in [c,r,l,h]})==1 and c['policy_hash']==sha
                records.append((c,r,l,h))
            if len(records)!=len(DEV):continue
            diffs=[c['burn']-r['burn'] for c,r,_,_ in records]
            ledger.append(dict(candidate=a,band=b,scenes=len(DEV),wins=sum(v<0 for v in diffs),
                ties=sum(v==0 for v in diffs),strict_best=sum(c['burn']<min(r['burn'],l['burn'],h['burn']) for c,r,l,h in records),
                mean_burn=mean(c['burn'] for c,_,_,_ in records),mean_delta=mean(diffs),
                delta_coverage=mean(c['coverage']-r['coverage'] for c,r,_,_ in records),
                delta_exploration=mean(c['exploration']-r['exploration'] for c,r,_,_ in records),
                mean_requests=mean(c['requests'] for c,_,_,_ in records),checkpoint_sha256=sha))
    dest=STORE/'development'/'candidate_ledger.csv'
    with dest.open('w') as f:
        w=csv.DictWriter(f,fieldnames=ledger[0]);w.writeheader();w.writerows(ledger)


if __name__=='__main__':write()
