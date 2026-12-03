"""Conservative paired-return regression, calibrated exclusively on the training scenes."""
import json
import numpy as np
import torch
from . import request_value as rv
from ..mac_gate import run


def load(timed=False):
    data={}
    for seed in rv.TRAIN:
        frames={}
        if timed:
            root,_=rv.source(seed)
            for line in (root/'public_prompts.jsonl').read_text().splitlines():
                p=json.loads(line)
                if p['ticket'].startswith(str(seed)+'-'):frames[p['context_sha256']]=p['frame']
        for prefix in (['timed'] if timed else ['forks','link']):
            for r in json.loads((rv.ROOT/f'{prefix}_{seed}.json').read_text()):
                if r['offset']>0:continue
                if timed:
                    f=dict(frames[r['context']])
                    f['delay_prediction']=rv.service(seed+70000,r['offset']).public(f)
                    r['x']=rv.timing_inputs(f).tolist()
                data[(r['context'],r['offset'])]=r
    return list(data.values())


def ridge(data,lam):
    x=np.array([r['x'] for r in data])
    y=np.array([r['adv'] for r in data]).clip(-40,40)
    mu=x.mean(0);sd=x.std(0).clip(.15,None)
    x=(x-mu)/sd; b=y.mean()
    w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*lam,x.T@(y-b))
    return mu,sd,w,b


def main(timed=False):
    rows=load(timed); records=[]
    for lam in [10,40,120,360]:
        preds={}
        for s in rv.TRAIN:
            mu,sd,w,b=ridge([r for r in rows if r['seed']!=s],lam)
            rr=[r for r in rows if r['seed']==s]
            preds[s]=(((np.array([r['x'] for r in rr])-mu)/sd)@w+b,np.array([r['adv'] for r in rr]))
        for margin in [0.,.75,1.5,3.]:
            parts=[dict(seed=s,defer=float((v<-margin).mean()),gain=float(np.where(v<-margin,-y,0.).mean())) for s,(v,y) in preds.items()]
            gain=np.array([p['gain'] for p in parts])
            records.append(dict(lam=lam,margin=margin,parts=parts,mean=float(gain.mean()),min=float(gain.min()),defer=float(np.mean([p['defer'] for p in parts])),score=float(gain.mean()-.35*gain.std())))
    viable=[r for r in records if r['defer']>=.05]
    selected=max(viable,key=lambda r:r['score'])
    mu,sd,w,b=ridge(rows,selected['lam'])
    # Serialize the linear map directly; adjusted advantage positive selects a request.
    ck=dict(format='paired-ridge',mean=torch.Tensor(mu),scale=torch.Tensor(sd),weights=torch.Tensor(w),
            intercept=float(b),margin=selected['margin'])
    name='timing' if timed else 'conservative'
    torch.save(ck,rv.ROOT/f'{name}.pt')
    run.atomic(rv.ROOT/('timing_calibration.json' if timed else 'calibration.json'),dict(selection='leave-one-training-seed-out mean minus 0.35 SD, minimum 5% deferral',selected=selected,grid=records,hash=rv.digest(rv.ROOT/f'{name}.pt')))
    print(selected)


if __name__=='__main__':
    import sys
    main('--timed' in sys.argv)
