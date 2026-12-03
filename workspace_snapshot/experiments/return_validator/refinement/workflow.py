"""Fit on completed training branches, then test the fixed model on the small panel."""
import argparse
import time
from .collect import cases
from .runtime import ROOT,read
from .small import run,score
from .value import train,VERSION


def workflow(workers):
    while any(not (ROOT/'training'/f'{s}_{b}'/'returns.json').exists() for s,b in cases()):
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(10)
    if not (ROOT/'models'/f'{VERSION}.json').exists():train()
    run('pilot',VERSION,workers)
    result=score('pilot',VERSION)
    print('pilot',result['passed'],result['profiles'],flush=True)
    if result['passed']:
        run('confirmation','accept',workers)
        run('confirmation',VERSION,workers)
        confirm=score('confirmation',VERSION)
        print('independent confirmation',confirm['passed'],confirm['profiles'],flush=True)
    # Further training or promotion is reviewed against BOTH small panels by coordinator.


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    workflow(a.workers)
