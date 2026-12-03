"""Fit relative Monte Carlo action values. Deploy conservatively against local RL."""
import argparse
import json
import numpy as np
import torch
from .core import FEATURES, ROOT, OLD_PANELS, state
from ..fire_gate.protocol import read, atomic, digest


def short_data():
    records=[]
    for path in sorted((OLD_PANELS[0]/'train'/'runs').iterdir()):
        if not (path/'forks.json').exists():continue
        frames={v['frame']['t']:v['frame'] for v in map(json.loads,(path/'public_prompts.jsonl').read_text().splitlines())}
        for row in read(path/'forks.json'):
            if row['t'] in frames:
                records.append(dict(seed=int(path.name.split('_')[0]),t=row['t'],hash=row['hash'],
                     x=state(frames[row['t']]),cost=row['burned']))
    return records


def terminal_data():
    records={}
    for path in sorted((ROOT/'branches').glob('*.json')):
        if path.suffix!='.json':continue
        r=read(path);k=(r['seed'],r['hash'])
        v=dict(seed=r['seed'],t=r['t'],hash=r['hash'],x=r['x'],
               cost=[a['burn'] if a else None for a in r['returns']])
        # Same visible frame can have different unobserved state. Keep those outcomes.
        identity=(k,tuple(v['cost']),tuple(v['x']))
        records[identity]=v
    return list(records.values())


def fit(rows,ridge):
    x=np.asarray([r['x'] for r in rows]); center=x.mean(axis=0);scale=x.std(axis=0).clip(.16,None)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    coefs=[]
    for a in (1,2):
        use=np.array([r['cost'][a] is not None for r in rows])
        y=np.array([r['cost'][0]-r['cost'][a] for r in rows if r['cost'][a] is not None])
        # A few states with very large fire losses are meaningful. Winsorize residuals only.
        design=z[use];w=np.ones(len(y));reg=ridge*np.eye(design.shape[1]);reg[0,0]=1.
        for _ in range(8):
            coef=np.linalg.solve(design.T@(w[:,None]*design)+reg,design.T@(w*y))
            w=np.minimum(1,35/np.maximum(1e-8,abs(y-design@coef)))
        coefs.append(coef.tolist())
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coefs,features=FEATURES)


def gains(params,x):
    v=np.r_[1.,(np.asarray(x)-params['center'])/params['scale']]
    return np.r_[0.,np.asarray(params['coef'])@v]


def choose(params,x,mask,draws=None):
    if 'crew_heads' in params:
        from .crew_value import predict
        a=predict(params,x,mask)
        return a,torch.nn.functional.one_hot(torch.tensor(a),3).float()
    if 'relative_heads' in params:
        from .relative import predict
        a=predict(params,x,mask)
        return a,torch.nn.functional.one_hot(torch.tensor(a),3).float()
    g=gains(params,x)
    # Positive margin is calibrated by scene-held-out terminal regret.
    g[1:]-=params['margin']
    g[~np.asarray(mask)]=-1e9
    if 'actor' in params:
        z=(np.asarray(x)-params['center'])/params['scale']
        logits=np.r_[1.,z]@np.asarray(params['actor']).T+np.clip(g/params['temperature'],-8,8)
        logits[~np.asarray(mask)]=-1e9
        prob=torch.tensor(logits,dtype=torch.float32).softmax(-1)
        if params.get('exploration',0):
            legal=torch.tensor(mask,dtype=prob.dtype)
            prob=(1-params['exploration'])*prob+params['exploration']*legal/legal.sum()
        return (int(torch.multinomial(prob,1,generator=draws)) if params.get('sample') else int(prob.argmax())),prob
    a=int(g.argmax());return a,torch.nn.functional.one_hot(torch.tensor(a),3).float()


def restore(version):
    return torch.load(ROOT/'models'/(version+'.pt'),weights_only=False,map_location='cpu')


def train(name,rows):
    path=ROOT/'models'/f'{name}.pt'
    if path.exists():raise ValueError(f'Already frozen: {path}')
    path.parent.mkdir(exist_ok=True)
    candidates=[]
    for ridge in (12.,48.,160.):
        predictions=[]
        for seed in sorted({r['seed'] for r in rows}):
            head=fit([r for r in rows if r['seed']!=seed],ridge)
            for r in rows:
                if r['seed']!=seed:continue
                scores=gains(head,r['x']); scores[[i for i,v in enumerate(r['cost']) if v is None]]=-1e9
                predictions.append((seed,scores,r['cost']))
        for margin in (0.,4.,10.):
            diffs={}
            for s,g,c in predictions:
                a=int(np.argmax(g-[0,margin,margin]));diffs.setdefault(s,[]).append(c[a]-c[0])
            avg=float(np.mean([np.mean(v) for v in diffs.values()]))
            candidates.append(dict(ridge=ridge,margin=margin,mean_minus_local=avg))
    best=min(candidates,key=lambda p:p['mean_minus_local'])
    model=dict(**fit(rows,best['ridge']),margin=best['margin'])
    torch.save(model,path)
    log=dict(method='fitted relative action values from matched simulation returns',n=len(rows),
             seeds=sorted({r['seed'] for r in rows}),checkpoint=digest(path),grouped_cv=candidates,
             selected=best,source='archived finite-horizon' if name=='warm' else '600-step terminal forks')
    atomic(path.with_suffix('.json'),log)
    atomic(path.with_suffix('.data.json'),rows)
    print(name,len(rows),best,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('version');args=ap.parse_args()
    train(args.version,short_data() if args.version=='warm' else terminal_data())
