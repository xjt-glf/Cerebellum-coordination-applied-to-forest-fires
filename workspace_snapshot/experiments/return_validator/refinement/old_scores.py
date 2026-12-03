"""Measure the old actor's decision margin against paired rewards on fresh training worlds."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata
from .. import common,engine
from ..evaluate import frozen
from .collect import TRAIN
from .runtime import ROOT,read,atomic,configure


def evaluate(job):
    s,b=job;configure();_,old=frozen()
    d=ROOT/'diagnosis'/f'old_score_{s}_{b}.json'
    if d.exists():return
    rows=[]
    def score(e,f,a,cmd,n,row):
        _,info=old(np.asarray(row['x'],np.float32))
        rows.append(dict(hash=row['hash'],arrival=row['arrival'],old_p_accept=info['probability_accept']))
    base,_=engine.run(s,b,0,engine.accept_all,f'measure_old_{s}_{b}',on_return=score)
    ref=read(ROOT/'training'/f'{s}_{b}/reference/result.json')
    assert (base['burn'],base['initial'])==(ref['burn'],ref['initial'])
    atomic(d,rows)


def summarize(jobs):
    joined=[]
    for s,b in jobs:
        labels=read(ROOT/'training'/f'{s}_{b}/returns.json')
        scores=read(ROOT/'diagnosis'/f'old_score_{s}_{b}.json')
        assert len(labels)==len(scores)
        for lab,pred in zip(labels,scores):
            assert lab['arrival']==pred['arrival'] and lab['hash']==pred['hash']
            joined.append(dict(seed=s,band=b,gain=lab['gain'],**pred))
    meaningful=[r for r in joined if r['gain']]
    pos=np.array([r['gain']>0 for r in meaningful]);p=np.array([1-r['old_p_accept'] for r in meaningful])
    n=pos.sum();neg=(~pos).sum()
    auc=float((rankdata(p)[pos].sum()-n*(n+1)/2)/(n*neg)) if n and neg else None
    veto=[r for r in joined if r['old_p_accept']<.5]
    result=dict(fresh_worlds=len(TRAIN),n=len(joined),old_vetoes=len(veto),veto_help=sum(r['gain']>0 for r in veto),
                veto_harm=sum(r['gain']<0 for r in veto),veto_tie=sum(r['gain']==0 for r in veto),
                score_auc_nonzero=auc,nonzero=len(meaningful),
                interpretation='One-veto paired comparisons, followed by accept-all. Repeated returns from the same scene are dependent.')
    atomic(ROOT/'diagnosis/old_margin_vs_return.json',result)
    print(result)


if __name__=='__main__':
    import time
    jobs=[(s,b) for i,s in enumerate(TRAIN) for b in (-1,i%5)]
    with ProcessPoolExecutor(2) as pool:list(pool.map(evaluate,jobs))
    while not all((ROOT/'training'/f'{s}_{b}/returns.json').exists() for s,b in jobs):time.sleep(10)
    summarize(jobs)
