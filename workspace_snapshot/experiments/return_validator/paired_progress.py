"""Live paired fire counts for seeds that have completed all four arms and repeats."""
import argparse
import time
from .common import ROOT,SEEDS,read,digest,baseline
from .evaluate import MANIFEST
from .report import CODES,PROFILES,write_csv


def completed_scene(seed,band,checkpoint):
    initial=set()
    burns={}
    rejected=0
    for arm in CODES:
        values=[]
        for repeat in range(3):
            if arm=='verified':
                path=ROOT/'formal'/f'{seed}_{band}_{repeat}'
                marker=path/'complete.json'
                if not marker.exists():return None
                done=read(marker)
                assert done['checkpoint']==checkpoint and done['result']==digest(path/'result.json')
            else:path=baseline(seed,band,repeat,arm)
            result=path/'result.json'
            if not result.exists():return None
            row=read(result)
            assert row['seed']==seed and row['repeat']==repeat
            initial.add(row['initial'])
            values.append(row['burn'])
            if arm=='verified':rejected+=row['rejected']
        burns[arm]=sum(values)/3
    assert len(initial)==1
    return dict(seed=seed,profile=band,repeats=3,**burns,delta_burn_vs_ppo=burns['verified']-burns['ranked1'],
                rejected_across_repeats=rejected)


def track(interval):
    ck=read(MANIFEST)['verifier_sha256']
    path=ROOT/'formal/paired_progress.csv'
    done={}
    while True:
        before=len(done)
        for s in SEEDS:
            for b in PROFILES:
                if (s,b) in done:continue
                if not (ROOT/'formal'/f'{s}_{b}_2/complete.json').is_file():continue
                r=completed_scene(s,b,ck)
                if r is not None:done[s,b]=r
        if len(done)>before:
            write_csv(path,[done[k] for k in sorted(done)])
            print(f'{len(done)}/{len(SEEDS)*len(PROFILES)} complete seed/profile pairs',flush=True)
        if len(done)==len(SEEDS)*len(PROFILES) or interval==0:return
        time.sleep(interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--interval',type=float,default=0)
    track(parser.parse_args().interval)
