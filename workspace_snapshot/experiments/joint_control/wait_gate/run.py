import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .common import ARMS,BASE,DEVELOPMENT,HELDOUT,OUT,configure_planner,register
from .selector import fit,predicted,WaitSelector
from ..fire_gate import episode as runner
from ..fire_gate.protocol import read,atomic,digest

def jobs(calls,workers):
    def invoke(args):
        with (OUT/('job_'+'_'.join(map(str,args[1:]))+'.log')).open('w') as logfile:
            subprocess.run([sys.executable,'-m',*map(str,args)],stdout=logfile,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(invoke,calls))

def freeze(anchors):
    rows=[read(OUT/'development'/'runs'/f'{s}_{t}.json') for s,ts in anchors.items() for t in ts]
    cv=[]
    for seed in anchors:
        train=[r for r in rows if r['seed']!=seed]
        head=fit(train)
        for r in rows:
            if r['seed']==seed:
                cv.append(dict(seed=seed,t=r['t'],estimate=predicted(head,r['features']),observed=r['hold_burn']-r['rl_wait_burn']))
    head=fit(rows)
    ck=torch.load(BASE,map_location='cpu',weights_only=False)
    selector=WaitSelector(head,ck['policy_hash'])
    model=dict(model=ck['model'],wait_head=head,policy_hash=selector.policy_hash,base_hash=ck['policy_hash'])
    tmp=OUT/'policy_2.tmp';torch.save(model,tmp);tmp.replace(OUT/'policy_2.pt')
    with (OUT/'development_pairs.csv').open('w',newline='') as f:
        fields=['seed','band','t','factual_action','prefix_burn','hold_burn','rl_wait_burn','state_hash']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    atomic(OUT/'fit.json',dict(head=head,seed_heldout_predictions=cv,
        method='Fitted relative action value from paired simulator returns; KL-regularized conditional policy improvement',
        n=len(rows),base_hash=ck['policy_hash'],policy_hash=selector.policy_hash,checkpoint=digest(OUT/'policy_2.pt')))

def evaluation(seed,arm):
    configure_planner();runner.OUT=OUT;runner.TEST=HELDOUT
    selector=None
    if arm=='policy':
        ck=torch.load(OUT/'policy_2.pt',map_location='cpu',weights_only=False)
        selector=WaitSelector(ck['wait_head'],ck['base_hash'])
        assert selector.policy_hash==ck['policy_hash']
    runner.play('test',seed,arm,2,wait_selector=selector)
def main():
    anchors=register()
    cls=__package__+'.collect';cmd=__package__+'.run'
    missing=[s for s in anchors if not (OUT/'development'/'runs'/f'{s}_base.json').exists()]
    if missing:jobs([(cls,s) for s in missing],5)
    # Interleave seeds rather than starting with four correlated branches of a single seed.
    branches=[(cls,s,anchors[s][i]) for i in (1,0,2,3) for s in anchors]
    jobs(branches,9)
    if not (OUT/'fit.json').exists():freeze(anchors)
    for arms in [('rl','h3'),('reference','old','policy')]:
        jobs([(cmd,'test',s,a) for s in HELDOUT for a in arms],len(arms)*len(HELDOUT))
if __name__=='__main__':
    if len(sys.argv)>1:evaluation(int(sys.argv[2]),sys.argv[3])
    else:main()
